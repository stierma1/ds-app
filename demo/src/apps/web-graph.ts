/**
 * A3 — Web Graph workbench.
 *
 * Drives the real `WebGraph` (aliases `WebGraphSolver` / `DynamicWebGraphSolver`) through its
 * public API only. PageRank is advanced one real power iteration per Step: each Step calls
 * `graph.pageRank({ damping, tolerance, maxIterations: 1, warmStart: ranks })` and adopts the
 * returned ranks. The graph drawing is reconstructed from `pages()` / `edges()`; the compressed
 * base/delta internals are not publicly dumpable, so only the real numeric stats are shown.
 */
import {
  WebGraph,
  type BowTieCategory,
  type BowTieResult,
  type HitsResult,
  type PageId,
  type PageRankResult,
} from "@ds/applications/web-graph/index.ts";
import { arrowMarker, haloText, svgEl, truncate } from "../viz/svg.ts";
import {
  badge,
  clamp,
  createStage,
  createTicker,
  createToolbar,
  createWorkbench,
  errorMessage,
  heatColor,
  htmlEl,
  legend,
  theme,
} from "./kit.ts";
import type { LegendItem, StageHandle, Ticker, Tone } from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Scenarios and constants                                                    */
/* -------------------------------------------------------------------------- */

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly pages: readonly string[];
  readonly edges: readonly (readonly [string, string])[];
}

const PRESETS: readonly Preset[] = [
  {
    id: "site",
    label: "Linked site — rank ≠ in-degree",
    description:
      "An eight-page site. PageRank ranks docs › blog › home, while raw in-degree ties home and docs at five links. Link position and feedback matter, not just how many links point in.",
    pages: ["home", "blog", "docs", "api", "pricing", "archive", "status", "about"],
    edges: [
      ["home", "blog"],
      ["home", "docs"],
      ["blog", "home"],
      ["blog", "docs"],
      ["docs", "home"],
      ["docs", "blog"],
      ["docs", "api"],
      ["api", "docs"],
      ["docs", "pricing"],
      ["pricing", "docs"],
      ["pricing", "home"],
      ["about", "home"],
      ["about", "docs"],
      ["blog", "archive"],
      ["archive", "blog"],
      ["api", "status"],
      ["status", "home"],
    ],
  },
  {
    id: "bowtie",
    label: "Bow tie — IN · core · OUT · tubes",
    description:
      "Two IN pages feed a three-page core SCC; OUT pages are downstream of it. tube-1 bridges IN-side to OUT-side, a dead-end page hangs off IN, and an island pair sits in its own SCC. Every role comes from bowTie().",
    pages: [
      "in-1",
      "in-2",
      "core-1",
      "core-2",
      "core-3",
      "out-1",
      "out-2",
      "tube-1",
      "tendril-1",
      "island-1",
      "island-2",
    ],
    edges: [
      ["in-1", "in-2"],
      ["in-2", "core-1"],
      ["core-1", "core-2"],
      ["core-2", "core-3"],
      ["core-3", "core-1"],
      ["core-2", "core-1"],
      ["core-2", "out-1"],
      ["out-1", "out-2"],
      ["in-2", "tube-1"],
      ["tube-1", "out-2"],
      ["in-2", "tendril-1"],
      ["island-1", "island-2"],
      ["island-2", "island-1"],
    ],
  },
  {
    id: "portal",
    label: "Portal vs authority — in-degree ≠ rank",
    description:
      "The portal H has eight outgoing links but only one incoming link; the sink T collects eight incoming links. T's raw in-degree is highest, yet PageRank puts the well-linked S1/S2 pair first: a link from a page that is itself important carries more weight.",
    pages: ["S1", "S2", "H", "T", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"],
    edges: [
      ["S1", "S2"],
      ["S2", "S1"],
      ["S2", "H"],
      ["H", "P1"],
      ["H", "P2"],
      ["H", "P3"],
      ["H", "P4"],
      ["H", "P5"],
      ["H", "P6"],
      ["H", "P7"],
      ["H", "P8"],
      ["P1", "T"],
      ["P2", "T"],
      ["P3", "T"],
      ["P4", "T"],
      ["P5", "T"],
      ["P6", "T"],
      ["P7", "T"],
      ["P8", "T"],
      ["T", "S1"],
    ],
  },
  {
    id: "crawl",
    label: "Crawl-like site — hub pages & loops",
    description:
      "A crawler's view of a content site: index, news, docs and blog hubs, article leaves, and loops such as news ↔ article1 and blog ↔ post1. News and its article cycle end up ahead of index even though index looks like the front door.",
    pages: ["index", "news", "docs", "blog", "guide", "api", "post1", "article1", "article2", "article3"],
    edges: [
      ["index", "news"],
      ["index", "docs"],
      ["index", "blog"],
      ["news", "article1"],
      ["news", "article2"],
      ["news", "article3"],
      ["article1", "news"],
      ["article2", "article1"],
      ["article3", "article2"],
      ["docs", "guide"],
      ["docs", "api"],
      ["guide", "index"],
      ["api", "guide"],
      ["blog", "post1"],
      ["post1", "blog"],
      ["post1", "docs"],
    ],
  },
];

const ROLE_ORDER: readonly BowTieCategory[] = ["core", "in", "out", "tubes", "tendrils"];
const ROLE_LABEL: Record<BowTieCategory, string> = {
  core: "core",
  in: "IN",
  out: "OUT",
  tubes: "tubes",
  tendrils: "tendrils",
};
const ROLE_COLORS: Record<BowTieCategory, string> = {
  core: "#4cc2ff",
  in: "#5ad48a",
  out: "#ffb454",
  tubes: "#c792ea",
  tendrils: "#8a9bb0",
};
const ROLE_TONES: Record<BowTieCategory, Tone> = {
  core: "accent",
  in: "good",
  out: "hot",
  tubes: "accent",
  tendrils: "muted",
};
const SCC_COLORS = ["#4cc2ff", "#5ad48a", "#ffb454", "#c792ea", "#ff7676", "#79d6d0", "#e6c07b", "#8ab4f8"];

const STAGE_W = 760;
const STAGE_H = 520;
const BASE_TICK_MS = 420;
const TOLERANCES = ["1e-4", "1e-6", "1e-9", "1e-12"] as const;

type Mode = "pagerank" | "hits" | "bowtie" | "scc";
type HitsMetric = "authority" | "hub";

const MODE_LABEL: Record<Mode, string> = {
  pagerank: "PageRank (stepped)",
  hits: "HITS",
  bowtie: "Bow tie",
  scc: "Strongly connected components",
};

const MODE_NOTE: Record<Mode, string> = {
  pagerank:
    "Step runs graph.pageRank({ warmStart, maxIterations: 1 }) — one true power iteration per press. Play repeats it. Reset returns to the uniform 1/n start. Node fill and size both follow the relative rank on this iteration.",
  hits:
    "One-shot graph.hits({ tolerance, maxIterations }). Authority is mass that flows in from good hubs; hub score is mass that flows out to good authorities. Choose which score colours the nodes with “HITS colour”.",
  bowtie:
    "graph.bowTie(): the largest SCC is the core. IN pages can reach the core, OUT pages are reachable from it, tubes connect IN-side to OUT-side without crossing the core, and everything else is a tendril.",
  scc:
    "graph.stronglyConnectedComponents(), listed sink-first. Nodes are coloured by component; the largest component is the bow-tie core. Counts and membership are reported directly by the solver.",
};

/* -------------------------------------------------------------------------- */
/* Small formatting helpers                                                   */
/* -------------------------------------------------------------------------- */

function fmtScore(value: number, digits = 4): string {
  if (!Number.isFinite(value)) return "—";
  if (value !== 0 && Math.abs(value) < 10 ** -digits) return value.toExponential(2);
  return value.toFixed(digits);
}

function fmtSci(value: number): string {
  if (!Number.isFinite(value)) return "—";
  return value === 0 ? "0" : value.toExponential(2);
}

function fmtSigned(value: number, digits = 4): string {
  const threshold = 0.5 * 10 ** -digits;
  if (value > threshold) return `+${value.toFixed(digits)}`;
  if (value < -threshold) return value.toFixed(digits);
  return "0";
}

function edgeKey(from: PageId, to: PageId): string {
  return JSON.stringify([from, to]);
}

/** Pick dark or light text for a solid node fill. Works for the rgb() strings heatColor returns. */
function readableTextOn(fill: string): string {
  let r = 0;
  let g = 0;
  let b = 0;
  const rgb = /^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/.exec(fill);
  if (rgb) {
    r = Number(rgb[1]);
    g = Number(rgb[2]);
    b = Number(rgb[3]);
  } else {
    const hex = /^#([0-9a-f]{6})$/i.exec(fill);
    if (!hex) return theme.text;
    const value = Number.parseInt(hex[1], 16);
    r = (value >> 16) & 255;
    g = (value >> 8) & 255;
    b = value & 255;
  }
  return 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#07121b" : theme.text;
}

function pageLabel(page: PageId, radius: number, fontSize: number): string {
  const usable = Math.max(10, radius * 2 - 3);
  const maxChars = Math.max(3, Math.floor(usable / (fontSize * 0.56)));
  return truncate(String(page), maxChars);
}

/* -------------------------------------------------------------------------- */
/* Mount                                                                      */
/* -------------------------------------------------------------------------- */

function mountWebGraph(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];

  function buildGraph(preset: Preset): WebGraph {
    return WebGraph.fromEdgeList(preset.edges, { pages: preset.pages });
  }

  let preset = initialPreset;
  let presetDirty = false;
  let graph = buildGraph(preset);
  const params = { damping: 0.85, tolerance: 1e-9, maxIterations: 100 };
  let mode: Mode = "pagerank";
  let hitsMetric: HitsMetric = "authority";
  let selected: PageId | null = null;

  interface RunState {
    pages: PageId[];
    ranks: Float64Array;
    previous: Float64Array | null;
    step: number;
    residual: number;
    converged: boolean;
    history: number[];
    result: PageRankResult | null;
  }

  interface CompareState {
    iterations: number;
    residual: number;
    converged: boolean;
    maxDiff: number;
    stepped: number;
  }

  interface View {
    pages: PageId[];
    edges: Array<readonly [PageId, PageId]>;
    indeg: Map<PageId, number>;
    outdeg: Map<PageId, number>;
    score: Map<PageId, number> | null;
    scoreLabel: string;
    order: PageId[];
    orderIndex: Map<PageId, number>;
    heatT: Map<PageId, number>;
    hits: HitsResult | null;
    bowtie: BowTieResult | null;
    scc: PageId[][] | null;
    componentIndex: Map<PageId, number>;
    componentSize: Map<PageId, number>;
  }

  let run: RunState;
  let lastCompare: CompareState | null = null;
  let hitsCache: HitsResult | null = null;
  let bowTieCache: BowTieResult | null = null;
  let sccCache: PageId[][] | null = null;
  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let edgeLayer: SVGGElement;
  let nodeLayer: SVGGElement;
  let arrowId = "";
  let arrowHotId = "";
  let sparkSvg: SVGSVGElement;
  let sparkResidualEl: HTMLElement;
  let sparkStepEl: HTMLElement;
  let sparkStateEl: HTMLElement;
  let scenarioSelect!: HTMLSelectElement;
  let modeSelect!: HTMLSelectElement;
  let hitsMetricSelect!: HTMLSelectElement;
  let toleranceSelect!: HTMLSelectElement;
  let pageInput!: HTMLInputElement;
  let fromInput!: HTMLInputElement;
  let toInput!: HTMLInputElement;
  let scenarioNote!: HTMLElement;
  let modeNote!: HTMLElement;
  let messageEl!: HTMLElement;
  let lastRenderError = "";

  function resetRun(): void {
    const pages = [...graph.pages()];
    const count = pages.length;
    const ranks = new Float64Array(count);
    ranks.fill(count > 0 ? 1 / count : 0);
    run = {
      pages,
      ranks,
      previous: null,
      step: 0,
      residual: Number.NaN,
      converged: false,
      history: [],
      result: null,
    };
    lastCompare = null;
  }

  function invalidateCaches(): void {
    hitsCache = null;
    bowTieCache = null;
    sccCache = null;
  }

  resetRun();

  function pageRankFinished(): boolean {
    return run.pages.length === 0 || run.converged || run.step >= params.maxIterations;
  }

  function ensureHits(): HitsResult {
    if (!hitsCache) {
      hitsCache = graph.hits({ tolerance: params.tolerance, maxIterations: params.maxIterations });
    }
    return hitsCache;
  }

  function ensureBowTie(): BowTieResult {
    if (!bowTieCache) bowTieCache = graph.bowTie();
    return bowTieCache;
  }

  function ensureScc(): PageId[][] {
    if (!sccCache) sccCache = graph.stronglyConnectedComponents();
    return sccCache;
  }

  function showMessage(text: string, tone: Tone = "muted"): void {
    messageEl.textContent = text;
    messageEl.className = `wb-msg wb-tone-${tone}`;
    messageEl.hidden = false;
  }

  function clearMessage(): void {
    messageEl.textContent = "";
    messageEl.hidden = true;
  }

  function pageRowId(page: PageId): string {
    return `page:${String(page)}`;
  }

  /* ---------------------------------------------------------------------- */
  /* Workbench + controls                                                   */
  /* ---------------------------------------------------------------------- */

  const wb = createWorkbench(host, {
    code: "A3",
    name: "Web Graph",
    tagline: "Follow the links, watch the ranks settle.",
    summary:
      "Build a small web of pages and links, then run PageRank, HITS or a bow-tie analysis and watch the ranks evolve iteration by iteration.",
    useCases:
      "Search engines and site analytics reason about a directed graph of pages and links, using link structure to estimate importance and authority. PageRank and HITS turn that graph into scores, while the bow-tie decomposition and strongly connected components reveal how the web is connected. This workbench lets you add pages and links, step a real PageRank solver one iteration at a time, and read each iteration's rank changes as a heat map, with HITS, bow-tie roles and SCCs available as one-shot views.",
    solver: "WebGraphSolver",
    stageTitle: "Reconstructed page-link graph",
    stageNote:
      "Nodes and arrows are drawn from WebGraph.pages() and edges(); the layout is reconstructed for readability. The compressed base/delta internals are not publicly dumpable, so only the solver's real numbers are shown: bitsPerEdge(), baseBitSize, deltaSize. Each PageRank Step is one real pageRank({ warmStart, maxIterations: 1 }) call.",
    statsTitle: "Solver state",
    inspectorTitle: "Pages by current score",
    logTitle: "Operation log",
    logCap: 160,
    transport: {
      label: "PageRank iteration",
      onPlay: () => playRun(),
      onPause: () => pauseRun(),
      onStep: () => manualStep(),
      onReset: () => resetPressed(),
      onSpeed: (speed) => setSpeed(speed),
    },
  });

  ticker = createTicker(onTick, BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* Scenario, mode and solver parameters */
  const controls = createToolbar({ ariaLabel: "Scenario, mode and solver parameters" });
  wb.tools.append(controls.element);
  scenarioSelect = controls.select(
    "Scenario",
    PRESETS.map((item) => ({ label: item.label, value: item.id })),
    preset.id,
    (value) => loadPreset(value),
  );
  scenarioSelect.id = "wg-preset";

  modeSelect = controls.select(
    "Mode",
    (Object.keys(MODE_LABEL) as Mode[]).map((item) => ({ label: MODE_LABEL[item], value: item })),
    mode,
    (value) => changeMode(value as Mode),
  );
  modeSelect.id = "wg-mode";

  hitsMetricSelect = controls.select(
    "HITS colour",
    [
      { label: "Authority", value: "authority" },
      { label: "Hubs", value: "hub" },
    ],
    hitsMetric,
    (value) => {
      hitsMetric = value === "hub" ? "hub" : "authority";
      wb.log.append(`HITS colour → ${hitsMetric === "hub" ? "hub scores" : "authority scores"}`, "accent");
      renderAll();
    },
  );
  hitsMetricSelect.id = "wg-hits-metric";

  controls.range("Damping", {
    min: 0.5,
    max: 0.95,
    step: 0.01,
    value: params.damping,
    format: (value) => value.toFixed(2),
    onInput: (value) => {
      if (value === params.damping) return;
      params.damping = value;
      onParametersChanged(`damping → ${value.toFixed(2)}`);
    },
  }).id = "wg-damping";

  toleranceSelect = controls.select(
    "Tolerance",
    TOLERANCES.map((value) => ({ label: value, value })),
    "1e-9",
    (value) => {
      const next = Number(value);
      if (!Number.isFinite(next) || next < 0) return;
      params.tolerance = next;
      onParametersChanged(`L1 tolerance → ${value}`);
    },
  );
  toleranceSelect.id = "wg-tolerance";

  controls.range("Max iterations", {
    min: 5,
    max: 300,
    step: 5,
    value: params.maxIterations,
    format: (value) => String(value),
    onInput: (value) => {
      if (value === params.maxIterations) return;
      params.maxIterations = Math.round(value);
      onParametersChanged(`iteration cap → ${params.maxIterations}`);
    },
  }).id = "wg-max-iter";

  const compareButton = controls.button("Compare one-shot", () => compareOneShot(), {
    primary: true,
    title: "Run a fresh one-shot pageRank and compare it with the stepped ranks",
  });
  compareButton.id = "wg-compare";
  const flushButton = controls.button("Flush delta", () => flushDelta(), {
    title: "Merge the pending delta into the compressed base",
  });
  flushButton.id = "wg-flush";
  const validateButton = controls.button("Validate", () => validateGraph(), {
    title: "Run WebGraph.validate()",
  });
  validateButton.id = "wg-validate";

  /* Page editor */
  const pageBar = createToolbar({ ariaLabel: "Page editor" });
  wb.tools.append(pageBar.element);
  pageInput = pageBar.text("Page", {
    placeholder: "docs",
    onInput: () => {},
    onEnter: () => addPage(),
    hint: "A page ID, e.g. docs or https://example.test/a",
  });
  pageInput.id = "wg-page-input";
  const addPageButton = pageBar.button("Add page", () => addPage(), {
    primary: true,
    title: "Add an isolated page",
  });
  addPageButton.id = "wg-add-page";
  const removePageButton = pageBar.button("Remove page", () => removePage(), {
    tone: "bad",
    title: "Rebuild the graph without the page in the Page field",
  });
  removePageButton.id = "wg-remove-page";

  /* Link editor */
  const linkBar = createToolbar({ ariaLabel: "Link editor" });
  wb.tools.append(linkBar.element);
  fromInput = linkBar.text("From", {
    placeholder: "home",
    onInput: () => {},
    onEnter: () => addLink(),
  });
  fromInput.id = "wg-from-input";
  toInput = linkBar.text("To", {
    placeholder: "docs",
    onInput: () => {},
    onEnter: () => addLink(),
  });
  toInput.id = "wg-to-input";
  const addLinkButton = linkBar.button("Add link", () => addLink(), {
    primary: true,
    title: "Add a directed link from → to",
  });
  addLinkButton.id = "wg-add-link";
  const deleteLinkButton = linkBar.button("Delete link", () => deleteLink(), {
    tone: "bad",
    title: "Delete the directed link from → to",
  });
  deleteLinkButton.id = "wg-delete-link";

  scenarioNote = htmlEl("p", { className: "wb-hint", text: preset.description });
  modeNote = htmlEl("p", { className: "wb-hint", text: MODE_NOTE[mode] });
  messageEl = htmlEl("p", {
    className: "wb-msg wb-tone-muted",
    attrs: { role: "status", "aria-live": "polite", id: "wg-message" },
  });
  messageEl.hidden = true;
  wb.tools.append(scenarioNote, modeNote, messageEl);

  /* Convergence strip (above the stage) */
  const sparkStrip = htmlEl("div", {
    attrs: { "data-testid": "wg-spark" },
  });
  sparkStrip.style.cssText =
    "display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;min-width:0;padding:8px 10px;border:1px solid var(--line,#26313e);border-radius:8px;background:#0a1119;";
  const sparkReadout = htmlEl("div");
  sparkReadout.style.cssText =
    "display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;min-width:0;color:#93a1b1;font-size:11px;";
  const residualLabel = htmlEl("span", { text: "L1 residual" });
  residualLabel.style.cssText = "letter-spacing:0.04em;text-transform:uppercase;font-size:10.5px;";
  sparkResidualEl = htmlEl("strong", {
    text: "—",
    attrs: { "data-testid": "wg-residual" },
  });
  sparkResidualEl.style.cssText = "color:#e6edf3;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;";
  sparkStepEl = htmlEl("span", { text: "step 0 / 100", attrs: { "data-testid": "wg-spark-step" } });
  sparkStateEl = htmlEl("span", { attrs: { "data-testid": "wg-spark-state" } });
  sparkReadout.append(residualLabel, sparkResidualEl, sparkStepEl, sparkStateEl);
  sparkSvg = svgEl("svg", {
    viewBox: "0 0 200 36",
    "aria-hidden": "true",
    style: "flex:1 1 170px;min-width:130px;height:36px;overflow:visible",
  });
  sparkStrip.append(sparkReadout, sparkSvg);
  wb.stageHost.append(sparkStrip);

  /* Stage */
  stage = createStage(wb.stageHost, {
    width: STAGE_W,
    height: STAGE_H,
    padding: 0,
    world: { x: 0, y: 0, width: STAGE_W, height: STAGE_H },
    ariaLabel:
      "Reconstructed directed page-link graph. Node fill and size show the current PageRank, HITS, bow-tie or SCC result; arrows are links.",
    minWidth: 560,
  });
  wb.addCleanup(() => stage.dispose());
  edgeLayer = stage.layer("edges");
  nodeLayer = stage.layer("nodes");
  arrowId = arrowMarker(stage.svg, theme.edge);
  arrowHotId = arrowMarker(stage.svg, theme.accent);

  /* Selecting a row selects its page */
  wb.inspector.tableHost.addEventListener("click", (event) => {
    const target = event.target as HTMLElement | null;
    const row = target?.closest?.("tr.wb-table-row") as HTMLTableRowElement | null;
    if (!row) return;
    const id = row.dataset.rowId ?? "";
    if (id.startsWith("page:")) selectPage(id.slice("page:".length));
  });

  wb.log.append(`scenario “${preset.label}” — ${preset.pages.length} pages, ${preset.edges.length} links, built by WebGraph.fromEdgeList`, "accent");
  wb.log.append("PageRank starts at the uniform 1/n vector. Press Step for one real iteration, or Play to repeat it.", "muted");
  renderAll();

  /* ---------------------------------------------------------------------- */
  /* PageRank stepping                                                      */
  /* ---------------------------------------------------------------------- */

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function stepPageRank(manual: boolean): boolean {
    if (mode !== "pagerank") return false;
    if (run.pages.length === 0) {
      if (manual) showMessage("The graph has no pages yet — load a scenario or add a page.", "bad");
      return false;
    }
    if (run.converged) {
      if (manual) {
        showMessage(
          `Already converged at step ${run.step} (residual ${fmtSci(run.residual)}). Press Reset or edit the graph to run again.`,
          "muted",
        );
      }
      return false;
    }
    if (run.step >= params.maxIterations) {
      if (manual) {
        showMessage(
          `Iteration cap (${params.maxIterations}) reached without meeting tolerance. Raise Max iterations, Compare one-shot, or Reset.`,
          "hot",
        );
      }
      return false;
    }
    let result: PageRankResult;
    try {
      result = graph.pageRank({
        damping: params.damping,
        tolerance: params.tolerance,
        maxIterations: 1,
        warmStart: run.ranks,
      });
    } catch (error) {
      stopPlayback();
      showMessage(`PageRank iteration failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`pageRank iteration failed: ${errorMessage(error)}`, "bad");
      return false;
    }
    run.previous = run.ranks;
    run.ranks = result.ranks;
    run.step += 1;
    run.residual = result.residual;
    run.converged = result.converged;
    run.result = result;
    run.history.push(result.residual);
    lastCompare = null;

    if (manual) {
      wb.log.append(
        `step ${run.step}: PageRank residual ${fmtSci(result.residual)}${result.converged ? " · converged" : ""}`,
        result.converged ? "good" : "muted",
      );
    } else if (result.converged) {
      wb.log.append(
        `converged at step ${run.step} · residual ${fmtSci(result.residual)} · damping ${params.damping.toFixed(2)}`,
        "good",
      );
    } else if (run.step >= params.maxIterations) {
      wb.log.append(
        `stopped at iteration cap ${params.maxIterations} · residual ${fmtSci(result.residual)} (not converged)`,
        "hot",
      );
    }
    if (result.converged || run.step >= params.maxIterations) stopPlayback();
    renderAll();
    return true;
  }

  function onTick(): void {
    if (mode !== "pagerank") {
      stopPlayback();
      return;
    }
    if (!stepPageRank(false)) stopPlayback();
  }

  function playRun(): void {
    if (mode !== "pagerank") {
      wb.transport?.setPlaying(false);
      showMessage("Stepping is a PageRank feature. Switch Mode to “PageRank (stepped)”.", "muted");
      return;
    }
    if (run.pages.length === 0) {
      wb.transport?.setPlaying(false);
      showMessage("The graph has no pages yet — load a scenario or add a page.", "bad");
      return;
    }
    if (pageRankFinished()) {
      wb.transport?.setPlaying(false);
      showMessage(
        run.converged
          ? `Already converged at step ${run.step}. Press Reset or edit the graph.`
          : `Iteration cap ${params.maxIterations} reached. Raise Max iterations or Reset.`,
        "muted",
      );
      return;
    }
    ticker?.start();
    renderTransport(buildView());
    wb.log.append(`play · one real PageRank iteration every ${Math.round(BASE_TICK_MS / currentSpeed)} ms`, "muted");
  }

  function pauseRun(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.log.append(`paused at step ${run.step}`, "muted");
    renderAll();
  }

  function manualStep(): void {
    stopPlayback();
    stepPageRank(true);
  }

  function resetPressed(): void {
    stopPlayback();
    resetRun();
    clearMessage();
    wb.log.append("reset · PageRank back to the uniform 1/n start (step 0)", "accent");
    renderAll();
  }

  let currentSpeed = 1;
  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    currentSpeed = speed;
    ticker?.setInterval(BASE_TICK_MS / speed);
    wb.log.append(`playback speed → ${speed}× (${Math.round(BASE_TICK_MS / speed)} ms per iteration)`, "muted");
  }

  /* ---------------------------------------------------------------------- */
  /* Cached one-shot views                                                  */
  /* ---------------------------------------------------------------------- */

  function buildView(): View {
    const pages = [...graph.pages()];
    const edges = [...graph.edges()];
    const indeg = new Map<PageId, number>();
    const outdeg = new Map<PageId, number>();
    for (const page of pages) {
      indeg.set(page, 0);
      outdeg.set(page, 0);
    }
    for (const [from, to] of edges) {
      outdeg.set(from, (outdeg.get(from) ?? 0) + 1);
      indeg.set(to, (indeg.get(to) ?? 0) + 1);
    }
    const index = new Map<PageId, number>();
    pages.forEach((page, position) => index.set(page, position));

    let score: Map<PageId, number> | null = null;
    let scoreLabel = "";
    let hits: HitsResult | null = null;
    let bowtie: BowTieResult | null = null;
    let scc: PageId[][] | null = null;
    if (mode === "pagerank") {
      score = new Map<PageId, number>();
      run.pages.forEach((page, position) => score!.set(page, run.ranks[position] ?? 0));
      scoreLabel = "Rank";
    } else if (mode === "hits") {
      hits = ensureHits();
      score = new Map<PageId, number>();
      const vector = hitsMetric === "authority" ? hits.authorities : hits.hubs;
      for (const page of pages) {
        const position = graph.indexOf(page);
        if (position !== undefined) score.set(page, vector[position] ?? 0);
      }
      scoreLabel = hitsMetric === "authority" ? "Authority" : "Hub";
    } else if (mode === "bowtie") {
      bowtie = ensureBowTie();
    } else {
      scc = ensureScc();
    }

    const order: PageId[] = [];
    const orderIndex = new Map<PageId, number>();
    const heatT = new Map<PageId, number>();
    if (score) {
      order.push(...pages);
      order.sort((left, right) => {
        const diff = (score!.get(right) ?? 0) - (score!.get(left) ?? 0);
        return diff !== 0 ? diff : (index.get(left) ?? 0) - (index.get(right) ?? 0);
      });
      order.forEach((page, position) => orderIndex.set(page, position));
      let low = Number.POSITIVE_INFINITY;
      let high = Number.NEGATIVE_INFINITY;
      for (const page of pages) {
        const value = score.get(page) ?? 0;
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
      const span = high - low;
      for (const page of pages) {
        heatT.set(page, span > 1e-12 ? ((score.get(page) ?? 0) - low) / span : 0.5);
      }
    }

    const componentIndex = new Map<PageId, number>();
    const componentSize = new Map<PageId, number>();
    if (scc) {
      scc.forEach((component, position) => {
        for (const page of component) {
          componentIndex.set(page, position);
          componentSize.set(page, component.length);
        }
      });
    }

    return {
      pages,
      edges,
      indeg,
      outdeg,
      score,
      scoreLabel,
      order,
      orderIndex,
      heatT,
      hits,
      bowtie,
      scc,
      componentIndex,
      componentSize,
    };
  }

  function compareOneShot(): void {
    if (mode !== "pagerank") {
      showMessage("One-shot comparison applies to PageRank. Switch Mode to “PageRank (stepped)”.", "bad");
      return;
    }
    if (run.pages.length === 0) {
      showMessage("The graph has no pages yet — nothing to compare.", "bad");
      return;
    }
    try {
      const oneShot = graph.pageRank({
        damping: params.damping,
        tolerance: params.tolerance,
        maxIterations: params.maxIterations,
      });
      let maxDiff = 0;
      const count = Math.min(oneShot.ranks.length, run.ranks.length);
      for (let position = 0; position < count; position += 1) {
        maxDiff = Math.max(maxDiff, Math.abs((oneShot.ranks[position] ?? 0) - (run.ranks[position] ?? 0)));
      }
      // Ranks are indexed by the same dense order because the graph has not changed since reset.
      const steppedFinished = run.step >= oneShot.iterations && (run.converged || run.step >= params.maxIterations);
      lastCompare = {
        iterations: oneShot.iterations,
        residual: oneShot.residual,
        converged: oneShot.converged,
        maxDiff,
        stepped: run.step,
      };
      const fits = maxDiff <= 1e-12;
      const message =
        `one-shot pageRank: ${oneShot.iterations} iterations, residual ${fmtSci(oneShot.residual)}, ${oneShot.converged ? "converged" : "not converged"} · ` +
        `stepped run is at step ${run.step} · max |stepped − one-shot| = ${fmtSci(maxDiff)}` +
        (steppedFinished ? (fits ? " · identical" : " · differs") : " · finish stepping for the end-to-end check");
      showMessage(message, fits && steppedFinished ? "good" : "muted");
      wb.log.append(
        `compare: one-shot ${oneShot.iterations} its / residual ${fmtSci(oneShot.residual)} vs stepped step ${run.step} → max |Δ| ${fmtSci(maxDiff)}`,
        fits && steppedFinished ? "good" : "muted",
      );
      renderAll();
    } catch (error) {
      showMessage(`One-shot compare failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`compare failed: ${errorMessage(error)}`, "bad");
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Editing                                                                */
  /* ---------------------------------------------------------------------- */

  function readPageInput(input: HTMLInputElement, label: string): string | null {
    const raw = input.value.trim();
    if (raw.length === 0) {
      showMessage(`Enter a page ID in the ${label} field first.`, "bad");
      input.focus();
      return null;
    }
    if (raw.length > 64) {
      showMessage("Page IDs are limited to 64 characters.", "bad");
      input.focus();
      return null;
    }
    return raw;
  }

  function reportRejected(action: string, error: unknown): void {
    const reason = errorMessage(error);
    showMessage(`Could not ${action} — ${reason}`, "bad");
    wb.log.append(`rejected ${action}: ${reason}`, "bad");
  }

  function afterGraphChanged(logLine: string, tone: Tone): void {
    stopPlayback();
    invalidateCaches();
    resetRun();
    if (selected !== null && !graph.hasPage(selected)) selected = null;
    presetDirty = true;
    wb.log.append(logLine, tone);
    renderAll();
  }

  function addPage(): void {
    const page = readPageInput(pageInput, "Page");
    if (page === null) return;
    try {
      const added = graph.addPage(page);
      if (!added) {
        showMessage(`Page “${page}” is already in the graph (it may have been auto-created by a link).`, "bad");
        wb.log.append(`addPage(${JSON.stringify(page)}) → false (already present)`, "bad");
        return;
      }
      pageInput.value = "";
      selected = page;
      showMessage(`Added page “${page}” as an isolated page. PageRank starts again from step 0.`, "good");
      afterGraphChanged(`addPage(${JSON.stringify(page)}) → true`, "good");
    } catch (error) {
      reportRejected(`add page ${JSON.stringify(page)}`, error);
    }
  }

  function removePage(): void {
    const page = readPageInput(pageInput, "Page");
    if (page === null) return;
    if (!graph.hasPage(page)) {
      showMessage(`Page “${page}” is not in the graph.`, "bad");
      wb.log.append(`remove page ${JSON.stringify(page)} → not found`, "bad");
      return;
    }
    try {
      const remainingPages = [...graph.pages()].filter((item) => item !== page);
      const remainingEdges = [...graph.edges()].filter(([from, to]) => from !== page && to !== page);
      const removedLinks = [...graph.edges()].length - remainingEdges.length;
      graph = WebGraph.fromEdgeList(remainingEdges, { pages: remainingPages });
      if (selected === page) selected = null;
      pageInput.value = "";
      showMessage(
        `Removed page “${page}” and ${removedLinks} incident link${removedLinks === 1 ? "" : "s"}. WebGraph has no removePage, so the graph was rebuilt through WebGraph.fromEdgeList from the remaining pages and edges.`,
        "good",
      );
      afterGraphChanged(
        `remove page ${JSON.stringify(page)} · rebuilt via fromEdgeList (${remainingPages.length} pages, ${remainingEdges.length} links, ${removedLinks} links dropped)`,
        "good",
      );
    } catch (error) {
      reportRejected(`remove page ${JSON.stringify(page)}`, error);
    }
  }

  function addLink(): void {
    const from = readPageInput(fromInput, "From");
    if (from === null) return;
    const to = readPageInput(toInput, "To");
    if (to === null) return;
    try {
      const created: string[] = [];
      if (!graph.hasPage(from)) created.push(from);
      if (!graph.hasPage(to)) created.push(to);
      const changed = graph.addEdge(from, to);
      if (!changed) {
        showMessage(`Link ${from} → ${to} already exists.`, "bad");
        wb.log.append(`addEdge(${JSON.stringify(from)}, ${JSON.stringify(to)}) → false (duplicate link)`, "bad");
        return;
      }
      const extras = created.length > 0 ? ` (auto-created page${created.length === 1 ? "" : "s"} ${created.join(", ")})` : "";
      showMessage(`Added link ${from} → ${to}${extras}. PageRank starts again from step 0.`, "good");
      afterGraphChanged(`addEdge(${JSON.stringify(from)}, ${JSON.stringify(to)}) → true${extras}`, "good");
    } catch (error) {
      reportRejected(`add link ${JSON.stringify(from)} → ${JSON.stringify(to)}`, error);
    }
  }

  function deleteLink(): void {
    const from = readPageInput(fromInput, "From");
    if (from === null) return;
    const to = readPageInput(toInput, "To");
    if (to === null) return;
    try {
      if (!graph.hasPage(from) || !graph.hasPage(to) || !graph.hasEdge(from, to)) {
        showMessage(`No link ${from} → ${to} to delete.`, "bad");
        wb.log.append(`deleteEdge(${JSON.stringify(from)}, ${JSON.stringify(to)}) → false (link not found)`, "bad");
        return;
      }
      const changed = graph.deleteEdge(from, to);
      if (!changed) {
        showMessage(`No link ${from} → ${to} to delete.`, "bad");
        wb.log.append(`deleteEdge(${JSON.stringify(from)}, ${JSON.stringify(to)}) → false`, "bad");
        return;
      }
      showMessage(`Deleted link ${from} → ${to}. PageRank starts again from step 0.`, "good");
      afterGraphChanged(`deleteEdge(${JSON.stringify(from)}, ${JSON.stringify(to)}) → true`, "good");
    } catch (error) {
      reportRejected(`delete link ${JSON.stringify(from)} → ${JSON.stringify(to)}`, error);
    }
  }

  function validateGraph(): void {
    try {
      const status = graph.validate();
      const ok = status === true;
      const text = ok
        ? "validate() passed: page numbering, base/delta sequences, edge counts and delegated connectivity agree."
        : `validate() reported: ${String(status)}`;
      showMessage(text, ok ? "good" : "bad");
      wb.log.append(text, ok ? "good" : "bad");
    } catch (error) {
      showMessage(`validate() threw — ${errorMessage(error)}`, "bad");
      wb.log.append(`validate() threw: ${errorMessage(error)}`, "bad");
    }
  }

  function flushDelta(): void {
    try {
      const before = graph.deltaSize;
      graph.flush();
      const after = graph.deltaSize;
      // flush() does not change the logical graph, so the current PageRank run and cached scores stay valid.
      const text = `flush(): merged pending delta into the compressed base (deltaSize ${before} → ${after}, baseBitSize ${graph.baseBitSize}, bitsPerEdge ${graph.bitsPerEdge().toFixed(2)})`;
      showMessage(text, "good");
      wb.log.append(text, "accent");
      renderAll();
    } catch (error) {
      showMessage(`flush() failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`flush() failed: ${errorMessage(error)}`, "bad");
    }
  }

  function loadPreset(presetId: string): void {
    const nextPreset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    stopPlayback();
    let nextGraph: WebGraph;
    try {
      nextGraph = buildGraph(nextPreset);
    } catch (error) {
      scenarioSelect.value = preset.id;
      const reason = errorMessage(error);
      showMessage(`Could not load scenario — ${reason}`, "bad");
      wb.log.append(`scenario ${JSON.stringify(presetId)} failed: ${reason}`, "bad");
      return;
    }
    preset = nextPreset;
    presetDirty = false;
    graph = nextGraph;
    selected = null;
    invalidateCaches();
    resetRun();
    scenarioSelect.value = preset.id;
    scenarioNote.textContent = preset.description;
    clearMessage();
    wb.log.append(
      `scenario “${preset.label}” — ${preset.pages.length} pages, ${preset.edges.length} links · PageRank run reset to step 0`,
      "accent",
    );
    renderAll();
  }

  function changeMode(next: Mode): void {
    if (next === mode) return;
    stopPlayback();
    mode = next;
    modeSelect.value = mode;
    modeNote.textContent = MODE_NOTE[mode];
    clearMessage();
    wb.log.append(`mode → ${MODE_LABEL[mode]}`, "accent");
    renderAll();
    if (mode === "hits" && hitsCache) {
      const result = hitsCache;
      wb.log.append(
        `HITS one-shot: ${result.iterations} iterations, residual ${fmtSci(result.residual)}, ${result.converged ? "converged" : "not converged"}, ${result.activeCount}/${run.pages.length} active pages`,
        result.converged ? "good" : "hot",
      );
    }
  }

  function onParametersChanged(label: string): void {
    stopPlayback();
    resetRun();
    invalidateCaches();
    modeNote.textContent = MODE_NOTE[mode];
    showMessage(`${label}. PageRank run reset to step 0 and one-shot views will be recomputed.`, "muted");
    wb.log.append(`${label} · run reset`, "accent");
    renderAll();
  }

  function selectPage(page: PageId): void {
    selected = graph.hasPage(page) ? page : null;
    renderAll();
  }

  /* ---------------------------------------------------------------------- */
  /* Rendering                                                              */
  /* ---------------------------------------------------------------------- */

  function renderAll(): void {
    try {
      if (selected !== null && !graph.hasPage(selected)) selected = null;
      modeNote.textContent = MODE_NOTE[mode];
      const view = buildView();
      updateLegend(view);
      renderTransport(view);
      renderStats(view);
      renderInspector(view);
      renderSpark(view);
      drawGraph(view);
      wb.setStageAside(`${MODE_LABEL[mode]} · ${preset.label}${presetDirty ? " (edited)" : ""}`);
      lastRenderError = "";
    } catch (error) {
      const text = errorMessage(error);
      showMessage(`Could not render the current view — ${text}`, "bad");
      if (text !== lastRenderError) {
        lastRenderError = text;
        wb.log.append(`view failed: ${text}`, "bad");
      }
    }
  }

  function updateLegend(view: View): void {
    let items: LegendItem[];
    if (mode === "pagerank" || mode === "hits") {
      const scoreWord = mode === "pagerank" ? "rank" : view.scoreLabel.toLowerCase();
      items = [
        { label: "low score", color: heatColor(0.04), shape: "dot" },
        { label: "mid", color: heatColor(0.5), shape: "dot" },
        { label: "high score", color: heatColor(1), shape: "dot" },
        { label: "link (from → to)", color: theme.edge, shape: "line" },
        { label: `node size = relative ${scoreWord}`, color: theme.muted, shape: "dot" },
      ];
    } else if (mode === "bowtie" && view.bowtie) {
      items = ROLE_ORDER.map((role) => ({
        label: `${ROLE_LABEL[role]} (${view.bowtie!.counts[role]})`,
        color: ROLE_COLORS[role],
        shape: "dot",
      }));
      items.push({ label: "link (from → to)", color: theme.edge, shape: "line" });
    } else {
      const components = view.scc ?? [];
      items = components.slice(0, 7).map((component, position) => ({
        label: `SCC ${position + 1} · ${component.length} page${component.length === 1 ? "" : "s"}`,
        color: SCC_COLORS[position % SCC_COLORS.length],
        shape: "dot",
      }));
      if (components.length > 7) {
        items.push({ label: `… ${components.length - 7} more SCCs`, color: theme.muted, shape: "dot" });
      }
      items.push({ label: "link (from → to)", color: theme.edge, shape: "line" });
    }
    legend(wb.legendHost, items);
  }

  function renderTransport(view: View): void {
    const transport = wb.transport;
    if (!transport) return;
    if (mode === "pagerank") {
      transport.setLabel("PageRank iteration");
      transport.setStepCount(run.step, params.maxIterations);
      let text = "";
      let tone: Tone = "muted";
      if (run.pages.length === 0) {
        text = "graph is empty";
        tone = "bad";
      } else if (run.converged) {
        text = `converged · residual ${fmtSci(run.residual)}`;
        tone = "good";
      } else if (run.step >= params.maxIterations) {
        text = `iteration cap reached · residual ${fmtSci(run.residual)}`;
        tone = "hot";
      } else if (ticker?.isRunning()) {
        text = "iterating real PageRank iterations…";
        tone = "accent";
      } else if (run.step === 0) {
        text = "ready · press Step for one real iteration";
        tone = "muted";
      } else {
        text = `paused · residual ${fmtSci(run.residual)}`;
        tone = "muted";
      }
      transport.setStatus(text, tone);
      const playing = ticker?.isRunning() ?? false;
      transport.playButton.disabled = pageRankFinished() || playing;
      transport.pauseButton.disabled = !playing;
      transport.stepButton.disabled = pageRankFinished();
      transport.resetButton.disabled = false;
      transport.speedSelect.disabled = false;
    } else {
      transport.setStepCount(0, 0);
      transport.setLabel("PageRank only");
      let text = "PageRank-only transport";
      if (mode === "hits" && view.hits) {
        text = `HITS one-shot · ${view.hits.iterations} iterations · residual ${fmtSci(view.hits.residual)}`;
      } else if (mode === "bowtie") {
        text = "bow tie is one-shot · switch Mode for stepped PageRank";
      } else if (mode === "scc") {
        text = "SCCs are one-shot · switch Mode for stepped PageRank";
      }
      transport.setStatus(text, "muted");
      transport.playButton.disabled = true;
      transport.pauseButton.disabled = true;
      transport.stepButton.disabled = true;
      transport.resetButton.disabled = true;
      transport.speedSelect.disabled = true;
    }
  }

  function renderStats(view: View): void {
    const isPageRank = mode === "pagerank";
    let iterationsText = "—";
    let residualText = "—";
    let convergedText = "—";
    let convergedTone: Tone = "muted";
    if (isPageRank) {
      iterationsText = String(run.step);
      residualText = run.step > 0 ? fmtSci(run.residual) : "—";
      if (run.step === 0) {
        convergedText = "not yet";
      } else if (run.converged) {
        convergedText = "yes";
        convergedTone = "good";
      } else if (run.step >= params.maxIterations) {
        convergedText = "no (cap)";
        convergedTone = "hot";
      } else {
        convergedText = "no";
      }
    } else if (mode === "hits" && view.hits) {
      iterationsText = String(view.hits.iterations);
      residualText = fmtSci(view.hits.residual);
      convergedText = view.hits.converged ? "yes" : "no";
      convergedTone = view.hits.converged ? "good" : "hot";
    }
    const rows: Array<{ key: string; value: string | Node; tone?: Tone }> = [
      { key: "Mode", value: MODE_LABEL[mode] },
      { key: "Pages", value: String(view.pages.length) },
      { key: "Links", value: String(view.edges.length) },
      { key: "bitsPerEdge()", value: graph.bitsPerEdge().toFixed(2) },
      { key: "baseBitSize", value: String(graph.baseBitSize) },
      { key: "deltaSize", value: String(graph.deltaSize) },
      { key: "Iterations", value: iterationsText },
      { key: "Residual (L1)", value: residualText },
      { key: "Converged", value: badge(convergedText, convergedTone) },
    ];
    if (isPageRank) {
      rows.push({ key: "Damping", value: params.damping.toFixed(2) });
      rows.push({ key: "Tolerance", value: params.tolerance.toExponential(0) });
    }
    if (mode === "hits" && view.hits) {
      rows.push({ key: "HITS active pages", value: `${view.hits.activeCount} / ${view.pages.length}` });
    }
    if (lastCompare) {
      const fits = lastCompare.maxDiff <= 1e-12;
      rows.push({
        key: "One-shot vs stepped",
        value: `max |Δ| ${fmtSci(lastCompare.maxDiff)} · one-shot ${lastCompare.iterations} its`,
        tone: fits ? "good" : "hot",
      });
    }
    wb.stats.setRows(rows);
  }

  function renderInspector(view: View): void {
    if (view.pages.length === 0) {
      wb.inspector.setAside("empty graph");
      wb.inspector.setTable(["Page", "Score"], [], "No pages yet — load a scenario or add a page.");
      return;
    }
    if (mode === "pagerank") {
      const rows = view.order.map((page, position) => {
        const internal = run.pages.indexOf(page);
        const previous = run.previous !== null && internal >= 0 ? run.previous[internal] : undefined;
        const current = internal >= 0 ? run.ranks[internal] ?? 0 : 0;
        return {
          id: pageRowId(page),
          cells: [
            String(position + 1),
            String(page),
            fmtScore(view.score?.get(page) ?? 0, 4),
            String(view.indeg.get(page) ?? 0),
            String(view.outdeg.get(page) ?? 0),
            previous === undefined ? "—" : fmtSigned(current - previous),
          ],
          highlight: page === selected,
        };
      });
      wb.inspector.setTable(["#", "Page", "Rank", "In", "Out", "Δ previous"], rows, "No pages yet.");
      if (run.result && run.step > 0) {
        const top = run.result.top(3);
        wb.inspector.setAside(
          `Top ${top.length} (result.top): ${top.map((entry) => `${entry.page} ${fmtScore(entry.rank, 3)}`).join(" · ")}`,
        );
      } else {
        wb.inspector.setAside(`Uniform start · 1/${view.pages.length} = ${fmtScore(1 / view.pages.length, 3)} each · not solved yet`);
      }
      return;
    }
    if (mode === "hits" && view.hits) {
      const hits = view.hits;
      const primaryLabel = view.scoreLabel;
      const secondaryLabel = hitsMetric === "authority" ? "Hub" : "Authority";
      const rows = view.order.map((page, position) => {
        const internal = graph.indexOf(page);
        const authorities = internal === undefined ? 0 : hits.authorities[internal] ?? 0;
        const hubs = internal === undefined ? 0 : hits.hubs[internal] ?? 0;
        const primary = hitsMetric === "authority" ? authorities : hubs;
        const secondary = hitsMetric === "authority" ? hubs : authorities;
        return {
          id: pageRowId(page),
          cells: [
            String(position + 1),
            String(page),
            fmtScore(primary, 4),
            fmtScore(secondary, 4),
            String(view.indeg.get(page) ?? 0),
            String(view.outdeg.get(page) ?? 0),
          ],
          highlight: page === selected,
        };
      });
      wb.inspector.setTable(["#", "Page", primaryLabel, secondaryLabel, "In", "Out"], rows, "No pages yet.");
      const top = hitsMetric === "authority" ? hits.topAuthorities(3) : hits.topHubs(3);
      wb.inspector.setAside(
        `Top ${top.length} by ${primaryLabel.toLowerCase()}: ${top.map((entry) => `${entry.page} ${fmtScore(entry.score, 3)}`).join(" · ")} · active ${hits.activeCount}/${view.pages.length}`,
      );
      return;
    }
    if (mode === "bowtie" && view.bowtie) {
      const bowtie = view.bowtie;
      const order = new Map(ROLE_ORDER.map((role, position) => [role, position]));
      const pages = [...view.pages].sort((left, right) => {
        const leftRole = bowtie.categoryOf(left) ?? "tendrils";
        const rightRole = bowtie.categoryOf(right) ?? "tendrils";
        return (order.get(leftRole) ?? 4) - (order.get(rightRole) ?? 4) || view.pages.indexOf(left) - view.pages.indexOf(right);
      });
      const rows = pages.map((page) => {
        const role = bowtie.categoryOf(page) ?? "tendrils";
        return {
          id: pageRowId(page),
          cells: [
            String(page),
            ROLE_LABEL[role],
            String(view.indeg.get(page) ?? 0),
            String(view.outdeg.get(page) ?? 0),
          ],
          tone: ROLE_TONES[role],
          highlight: page === selected,
        };
      });
      wb.inspector.setTable(["Page", "Bow-tie role", "In", "Out"], rows, "No pages yet.");
      wb.inspector.setAside(
        `core ${bowtie.counts.core} · IN ${bowtie.counts.in} · OUT ${bowtie.counts.out} · tubes ${bowtie.counts.tubes} · tendrils ${bowtie.counts.tendrils} · ${bowtie.sccCount} SCCs`,
      );
      return;
    }
    if (mode === "scc" && view.scc) {
      const components = view.scc;
      let largest = 0;
      components.forEach((component, position) => {
        if (component.length > (components[largest]?.length ?? 0)) largest = position;
      });
      const rows = components.map((component, position) => ({
        id: `scc:${position}`,
        cells: [
          `SCC ${position + 1}`,
          component
            .map((page) => String(page))
            .sort()
            .join(", "),
          String(component.length),
        ],
        tone: (position === largest ? "good" : "muted") as Tone,
      }));
      wb.inspector.setTable(["Component (sink-first)", "Pages", "Size"], rows, "The graph has no components.");
      wb.inspector.setAside(
        `${components.length} SCC${components.length === 1 ? "" : "s"} · largest has ${components[largest]?.length ?? 0} page${(components[largest]?.length ?? 0) === 1 ? "" : "s"} (the bow-tie core)`,
      );
      return;
    }
    wb.inspector.setTable(["Page"], view.pages.map((page) => ({ id: pageRowId(page), cells: [String(page)] })));
  }

  function drawSpark(history: readonly number[]): void {
    sparkSvg.replaceChildren();
    if (history.length === 0) {
      sparkSvg.append(
        svgEl(
          "text",
          {
            x: 100,
            y: 21,
            fill: theme.faint,
            "font-size": 10.5,
            "font-family": theme.font,
            "text-anchor": "middle",
          },
          ["L1 residual after each Step appears here"],
        ),
      );
      return;
    }
    const W = 200;
    const H = 36;
    const padX = 7;
    const padY = 5;
    const exponents = history.map((value) => Math.log10(Math.max(value, 1e-300)));
    const high = Math.max(0, Math.ceil(Math.max(...exponents)));
    let low = Math.min(Math.floor(Math.min(...exponents)), -3);
    if (high - low < 2) low = high - 2;
    const x = (position: number): number =>
      history.length === 1 ? W / 2 : padX + (position / (history.length - 1)) * (W - 2 * padX);
    const y = (exponent: number): number => padY + ((high - exponent) / (high - low)) * (H - 2 * padY);
    sparkSvg.append(
      svgEl("line", { x1: padX, y1: H - padY, x2: W - padX, y2: H - padY, stroke: theme.line, "stroke-width": 1 }),
    );
    const toleranceExponent = Math.log10(Math.max(params.tolerance, 1e-300));
    if (toleranceExponent >= low && toleranceExponent <= high) {
      sparkSvg.append(
        svgEl("line", {
          x1: padX,
          y1: y(toleranceExponent),
          x2: W - padX,
          y2: y(toleranceExponent),
          stroke: theme.faint,
          "stroke-width": 1,
          "stroke-dasharray": "3 3",
        }),
      );
    }
    const points = exponents.map((exponent, position) => `${x(position).toFixed(1)},${y(exponent).toFixed(1)}`).join(" ");
    sparkSvg.append(
      svgEl("polyline", {
        points,
        fill: "none",
        stroke: theme.accent,
        "stroke-width": 1.6,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
      }),
    );
    const last = exponents.length - 1;
    sparkSvg.append(svgEl("circle", { cx: x(last), cy: y(exponents[last] ?? 0), r: 2.6, fill: theme.hot }));
  }

  function renderSpark(view: View): void {
    if (mode === "pagerank") {
      sparkResidualEl.textContent = run.step > 0 ? fmtSci(run.residual) : "—";
      sparkStepEl.textContent = `step ${run.step} / ${params.maxIterations}`;
      if (run.pages.length === 0) {
        sparkStateEl.replaceChildren(badge("empty graph", "bad"));
      } else if (run.converged) {
        sparkStateEl.replaceChildren(badge("converged", "good"));
      } else if (run.step >= params.maxIterations) {
        sparkStateEl.replaceChildren(badge("cap reached", "hot"));
      } else if (run.step === 0) {
        sparkStateEl.replaceChildren(badge("ready", "muted"));
      } else {
        sparkStateEl.replaceChildren(badge("not converged yet", "muted"));
      }
      drawSpark(run.history);
      return;
    }
    if (mode === "hits" && view.hits) {
      sparkResidualEl.textContent = fmtSci(view.hits.residual);
      sparkStepEl.textContent = `${view.hits.iterations} iterations · one-shot`;
      sparkStateEl.replaceChildren(badge(view.hits.converged ? "converged" : "not converged", view.hits.converged ? "good" : "hot"));
      drawSpark([]);
      return;
    }
    sparkResidualEl.textContent = "—";
    if (mode === "bowtie") {
      sparkStepEl.textContent = view.bowtie ? `${view.bowtie.sccCount} SCCs · one-shot` : "one-shot";
      sparkStateEl.replaceChildren(badge("decomposed", "accent"));
      drawSpark([]);
    } else {
      sparkStepEl.textContent = view.scc ? `${view.scc.length} SCCs · one-shot` : "one-shot";
      sparkStateEl.replaceChildren(badge("decomposed", "accent"));
      drawSpark([]);
    }
  }

  function computePositions(pages: readonly PageId[]): Map<PageId, { x: number; y: number }> {
    const positions = new Map<PageId, { x: number; y: number }>();
    const count = pages.length;
    const centerX = STAGE_W / 2;
    const centerY = STAGE_H / 2 - 8;
    if (count === 0) return positions;
    if (count === 1) {
      positions.set(pages[0], { x: centerX, y: centerY });
      return positions;
    }
    const radiusX = clamp(120 + count * 12, 190, 300);
    const radiusY = clamp(100 + count * 5, 125, 190);
    pages.forEach((page, position) => {
      const angle = -Math.PI / 2 + (position / count) * Math.PI * 2;
      positions.set(page, {
        x: centerX + Math.cos(angle) * radiusX,
        y: centerY + Math.sin(angle) * radiusY,
      });
    });
    return positions;
  }

  function nodeFill(page: PageId, view: View): string {
    if (mode === "pagerank" || mode === "hits") return heatColor(view.heatT.get(page) ?? 0.5);
    if (mode === "bowtie" && view.bowtie) return ROLE_COLORS[view.bowtie.categoryOf(page) ?? "tendrils"];
    const component = view.componentIndex.get(page) ?? 0;
    return SCC_COLORS[component % SCC_COLORS.length];
  }

  function nodeSubLabel(page: PageId, view: View): string {
    if (mode === "pagerank") {
      const position = (view.orderIndex.get(page) ?? 0) + 1;
      return `#${position} · ${fmtScore(view.score?.get(page) ?? 0, 3)}`;
    }
    if (mode === "hits") {
      const position = (view.orderIndex.get(page) ?? 0) + 1;
      return `#${position} · ${view.scoreLabel === "Authority" ? "A" : "H"} ${fmtScore(view.score?.get(page) ?? 0, 3)}`;
    }
    if (mode === "bowtie" && view.bowtie) {
      return ROLE_LABEL[view.bowtie.categoryOf(page) ?? "tendrils"].toUpperCase();
    }
    if (mode === "scc") {
      const component = view.componentIndex.get(page);
      if (component === undefined) return "—";
      return `SCC ${component + 1} · ${view.componentSize.get(page) ?? 0}`;
    }
    return "";
  }

  function drawGraph(view: View): void {
    edgeLayer.replaceChildren();
    nodeLayer.replaceChildren();
    const pages = view.pages;
    if (pages.length === 0) {
      nodeLayer.append(
        svgEl(
          "text",
          {
            x: STAGE_W / 2,
            y: STAGE_H / 2,
            fill: theme.muted,
            "font-size": 15,
            "font-family": theme.font,
            "text-anchor": "middle",
          },
          ["No pages yet — load a scenario or use Add page to begin."],
        ),
      );
      return;
    }
    const positions = computePositions(pages);
    const radii = new Map<PageId, number>();
    for (const page of pages) {
      let radius: number;
      if (mode === "pagerank" || mode === "hits") {
        const heat = view.heatT.get(page) ?? 0.5;
        radius = 12 + 20 * Math.sqrt(clamp(heat, 0, 1));
      } else {
        radius = 13 + Math.min(view.outdeg.get(page) ?? 0, 8) * 1.8;
      }
      radii.set(page, radius);
    }
    const edgeSet = new Set(view.edges.map(([from, to]) => edgeKey(from, to)));

    /* Edges first so nodes cover their endpoints. */
    for (const [from, to] of view.edges) {
      const fromPos = positions.get(from);
      const toPos = positions.get(to);
      if (!fromPos || !toPos) continue;
      const fromRadius = radii.get(from) ?? 13;
      const toRadius = radii.get(to) ?? 13;
      const incident = selected !== null && (from === selected || to === selected);
      const dimmed = selected !== null && !incident;
      const stroke = incident ? theme.accent : theme.edge;
      const marker = incident ? arrowHotId : arrowId;
      const opacity = dimmed ? 0.2 : incident ? 0.95 : 0.72;

      if (from === to) {
        const x = fromPos.x;
        const y = fromPos.y;
        const r = fromRadius;
        const loop = `M ${(x - r * 0.35).toFixed(1)} ${(y - r * 0.9).toFixed(1)} C ${(x - r * 1.2).toFixed(1)} ${(y - r * 1.8).toFixed(1)}, ${(x + r * 1.2).toFixed(1)} ${(y - r * 1.8).toFixed(1)}, ${(x + r * 0.35).toFixed(1)} ${(y - r * 0.9).toFixed(1)}`;
        edgeLayer.append(
          svgEl("path", {
            d: loop,
            fill: "none",
            stroke,
            "stroke-width": incident ? 2 : 1.3,
            "marker-end": `url(#${marker})`,
            opacity,
            "data-from": String(from),
            "data-to": String(to),
            class: "wg-edge",
          }),
        );
        continue;
      }

      const dx = toPos.x - fromPos.x;
      const dy = toPos.y - fromPos.y;
      const length = Math.hypot(dx, dy) || 1;
      const reverse = edgeSet.has(edgeKey(to, from));
      const sign = String(from) < String(to) ? 1 : -1;
      const bend = reverse ? 18 * sign : 0;
      const controlX = (fromPos.x + toPos.x) / 2 + (-dy / length) * bend;
      const controlY = (fromPos.y + toPos.y) / 2 + (dx / length) * bend;
      const toward = (x: number, y: number, distance: number): { x: number; y: number } => {
        const vx = controlX - x;
        const vy = controlY - y;
        const magnitude = Math.hypot(vx, vy) || 1;
        return { x: x + (vx / magnitude) * distance, y: y + (vy / magnitude) * distance };
      };
      const start = toward(fromPos.x, fromPos.y, fromRadius + 2);
      const end = toward(toPos.x, toPos.y, toRadius + 5);
      const path = `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${controlX.toFixed(1)} ${controlY.toFixed(1)} ${end.x.toFixed(1)} ${end.y.toFixed(1)}`;
      edgeLayer.append(
        svgEl("path", {
          d: path,
          fill: "none",
          stroke,
          "stroke-width": incident ? 2 : 1.3,
          "stroke-linecap": "round",
          "marker-end": `url(#${marker})`,
          opacity,
          "data-from": String(from),
          "data-to": String(to),
          class: "wg-edge",
        }),
      );
    }

    /* Nodes on top. */
    const labelSize = pages.length > 18 ? 8.5 : 9.5;
    for (const page of pages) {
      const position = positions.get(page);
      if (!position) continue;
      const radius = radii.get(page) ?? 13;
      const fill = nodeFill(page, view);
      const textFill = readableTextOn(fill);
      const isSelected = selected === page;
      const subLabel = nodeSubLabel(page, view);
      const group = svgEl("g", {
        class: "wg-node",
        "data-page": String(page),
        transform: `translate(${position.x.toFixed(1)} ${position.y.toFixed(1)})`,
        tabindex: "0",
        role: "button",
        "aria-label": `${String(page)}${subLabel ? `, ${subLabel}` : ""}`,
        style: "cursor:pointer;outline:none",
      });
      group.append(svgEl("title", {}, [`${String(page)} · ${subLabel}`]));
      if (isSelected) {
        group.append(
          svgEl("circle", {
            r: (radius + 5).toFixed(1),
            fill: "none",
            stroke: theme.text,
            "stroke-width": 1.4,
            "stroke-dasharray": "3 3",
            opacity: 0.75,
          }),
        );
      }
      group.append(
        svgEl("circle", {
          r: radius.toFixed(1),
          fill,
          stroke: isSelected ? theme.text : "#0b121a",
          "stroke-width": isSelected ? 3 : 1.5,
        }),
      );
      const fontSize = Math.min(11.5, Math.max(8.5, radius * 0.48));
      group.append(
        svgEl(
          "text",
          {
            x: 0,
            y: 0,
            fill: textFill,
            "font-size": fontSize.toFixed(1),
            "font-family": theme.font,
            "font-weight": 700,
            "text-anchor": "middle",
            "dominant-baseline": "central",
          },
          [pageLabel(page, radius, fontSize)],
        ),
      );
      if (subLabel.length > 0) {
        group.append(haloText(0, radius + 13, subLabel, { size: labelSize, fill: theme.muted, anchor: "middle", mono: true }));
      }
      group.addEventListener("click", () => selectPage(page));
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          selectPage(page);
        }
      });
      nodeLayer.append(group);
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Lifecycle                                                              */
  /* ---------------------------------------------------------------------- */

  return {
    dispose() {
      stopPlayback();
      wb.dispose();
    },
  };
}

export const webGraphApp: AppDefinition = {
  id: "web-graph",
  code: "A3",
  name: "Web Graph",
  tagline: "Follow the links, watch the ranks settle.",
  summary:
    "Build a small web of pages and links, then run PageRank, HITS or a bow-tie analysis and watch the ranks evolve iteration by iteration.",
  useCases:
    "Search engines and site analytics reason about a directed graph of pages and links, using link structure to estimate importance and authority. PageRank and HITS turn that graph into scores, while the bow-tie decomposition and strongly connected components reveal how the web is connected. This workbench lets you add pages and links, step a real PageRank solver one iteration at a time, and read each iteration's rank changes as a heat map, with HITS, bow-tie roles and SCCs available as one-shot views.",
  solver: "WebGraphSolver",
  mount(host) {
    return mountWebGraph(host);
  },
};
