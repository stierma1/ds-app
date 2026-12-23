/**
 * A8 — Collision Detection workbench.
 *
 * Every body, AABB, candidate pair, contact (point, normal, depth), GJK distance/gap, time
 * of impact and continuous hit on screen comes from the real `CollisionWorld`. The browser
 * panel only projects x/y to SVG and turns vectors into arrows.
 *
 * Broad-phase comparison note: all five broad phases are exact AABB filters, so on the same
 * body state they return the same candidate set. The workbench therefore shows BOTH the real
 * candidate count and a measured refresh time per phase, and reports the brute-force scan
 * size n(n-1)/2 separately rather than pretending the candidate sets differ.
 */
import {
  CollisionWorld,
  gjkDistance,
  quatFromEuler,
  rotateVec3,
} from "@ds/applications/collision/index.ts";
import type {
  BodyInput,
  BroadPhaseKind,
  CollisionBody,
  CollisionShape,
  Contact,
  ContinuousContact,
  ContinuousHit,
  GjkResult,
} from "@ds/applications/collision/index.ts";
import { haloText } from "../viz/svg.ts";
import {
  badge,
  clamp,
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
  InspectorKeyValue,
  InspectorTableRow,
  LegendItem,
  StageHandle,
  Ticker,
  Tone,
} from "./kit.ts";
import type { AppDefinition } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Constants and scene model                                                   */
/* -------------------------------------------------------------------------- */

const WORLD = { x: 0, y: 0, width: 160, height: 90 } as const;
/** Fixed integration step handed to solver.step(); speeds only change how many steps play per second. */
const DT = 1 / 30;
const TICK_MS = 50;
const STAGE_WIDTH = 820;
const STAGE_HEIGHT = 470;
const STAGE_PADDING = 28;
const MAX_STEPS_PER_TICK = 16;
const PHASE_REFRESH_MS = 500;

interface PhaseDef {
  readonly id: BroadPhaseKind;
  readonly label: string;
  readonly short: string;
  readonly note: string;
}

const PHASES: readonly PhaseDef[] = [
  { id: "brute", label: "Brute force", short: "brute", note: "tests every pair: n(n−1)/2 AABB checks" },
  { id: "sweep-and-prune", label: "Sweep and prune", short: "SAP", note: "sorts endpoints and sweeps one axis" },
  { id: "bvh", label: "Bounding volume hierarchy", short: "BVH", note: "AABB tree, refit or rebuilt each frame" },
  { id: "spatial-hash", label: "Spatial hash", short: "hash", note: "hashes centres into cells sized by the largest extent" },
  { id: "octree", label: "Octree", short: "octree", note: "loose octree over body centres" },
];
const DEFAULT_PHASE: BroadPhaseKind = "sweep-and-prune";
const DEFAULT_PHASE_INFO = PHASES[1] as PhaseDef;

interface BodySpec {
  readonly id: string;
  readonly shape: "box" | "circle";
  readonly x: number;
  readonly y: number;
  readonly w?: number;
  readonly h?: number;
  readonly r?: number;
  readonly vx: number;
  readonly vy: number;
  readonly isStatic?: boolean;
  readonly angle?: number;
}

interface BulletMeta {
  readonly bulletId: string;
  readonly wallId: string;
  readonly horizon: number;
}

interface PresetDef {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly bodies: readonly BodySpec[];
  readonly bullet?: BulletMeta;
}

interface Probe {
  readonly a: string;
  readonly b: string;
  readonly candidate: boolean;
  readonly contact: Contact | null;
  readonly test: boolean;
  readonly distance: number;
  readonly gap: GjkResult | null;
  readonly sweep: ContinuousHit | null;
}

interface PhaseRow {
  readonly kind: BroadPhaseKind;
  readonly candidates: number;
  readonly us: number;
}

function boxSpec(
  id: string,
  x: number,
  y: number,
  w: number,
  h: number,
  vx = 0,
  vy = 0,
  extra: { isStatic?: boolean; angle?: number } = {},
): BodySpec {
  return { id, shape: "box", x, y, w, h, vx, vy, ...extra };
}

function circleSpec(
  id: string,
  x: number,
  y: number,
  r: number,
  vx = 0,
  vy = 0,
  extra: { isStatic?: boolean; angle?: number } = {},
): BodySpec {
  return { id, shape: "circle", x, y, r, vx, vy, ...extra };
}

function pileBodies(): BodySpec[] {
  const bodies: BodySpec[] = [];
  const cols = 4;
  const rows = 3;
  const spacingX = 8.2;
  const spacingY = 6.2;
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const x = 80 + (col - (cols - 1) / 2) * spacingX;
      const y = 45 + (row - (rows - 1) / 2) * spacingY;
      bodies.push(
        boxSpec(
          `pile-${row * cols + col + 1}`,
          x,
          y,
          9,
          7,
          (80 - x) * 0.3,
          (45 - y) * 0.3,
          { angle: row === 0 && col === 3 ? 0.28 : row === 2 && col === 0 ? -0.22 : 0 },
        ),
      );
    }
  }
  return bodies;
}

function streamBodies(): BodySpec[] {
  const bodies: BodySpec[] = [];
  for (let row = 0; row < 2; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      const y = 28 + row * 34;
      const xLeft = 18 + col * 13;
      const xRight = 142 - col * 13;
      const leftIsCircle = (row + col) % 2 === 0;
      const leftId = `left-${row * 4 + col + 1}`;
      const rightId = `right-${row * 4 + col + 1}`;
      bodies.push(
        leftIsCircle
          ? circleSpec(leftId, xLeft, y, 3.4, 22, 0)
          : boxSpec(leftId, xLeft, y, 7, 7, 22, 0),
      );
      bodies.push(
        leftIsCircle
          ? boxSpec(rightId, xRight, y, 7, 7, -22, 0)
          : circleSpec(rightId, xRight, y, 3.4, -22, 0),
      );
    }
  }
  return bodies;
}

function sparseDenseBodies(): BodySpec[] {
  const bodies: BodySpec[] = [];
  const sparse: ReadonlyArray<readonly [number, number]> = [
    [14, 22],
    [38, 20],
    [62, 24],
    [16, 64],
    [40, 66],
    [64, 62],
  ];
  sparse.forEach(([x, y], index) => {
    const id = `sparse-${index + 1}`;
    const vy = (index % 3 - 1) * 1.2;
    bodies.push(
      index % 2 === 0
        ? circleSpec(id, x, y, 3.2, 1.5, vy)
        : boxSpec(id, x, y, 6, 6, -1.5, vy),
    );
  });
  for (let row = 0; row < 4; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      bodies.push(
        boxSpec(
          `dense-${row * 4 + col + 1}`,
          102 + col * 6.6,
          27 + row * 7.4,
          7,
          8,
          (col - 1.5) * 0.5,
          (row - 1.5) * 0.5,
        ),
      );
    }
  }
  return bodies;
}

function bulletBodies(): BodySpec[] {
  return [
    circleSpec("bullet", 5.5, 45, 0.5, 180, 0),
    boxSpec("wall", 128, 45, 3, 44, 0, 0, { isStatic: true }),
    boxSpec("decoy-box-1", 80, 20, 6, 6, -6, 0),
    circleSpec("decoy-circle-1", 74, 72, 3, 4, -3),
    boxSpec("decoy-box-2", 104, 76, 8, 5, -8, 0),
    circleSpec("decoy-circle-2", 48, 24, 2.5, 3, 4),
    boxSpec("post", 34, 74, 5, 5, 0, 0, { isStatic: true }),
    circleSpec("bumper", 142, 78, 4, 0, 0, { isStatic: true }),
  ];
}

const PRESETS: readonly PresetDef[] = [
  {
    id: "pile",
    label: "Box pile",
    description:
      "Twelve slightly overlapping boxes drift inward through each other. A dense scene with many candidates and many real contacts.",
    bodies: pileBodies(),
  },
  {
    id: "streams",
    label: "Two streams",
    description:
      "Two eight-body streams move toward each other at 22 units/s. At reset there are zero candidate pairs even though 120 pairs exist; watch them appear as the streams cross.",
    bodies: streamBodies(),
  },
  {
    id: "sparse-dense",
    label: "Sparse + dense",
    description:
      "Six well-separated bodies beside a 4×4 dense pile. Most candidates and contacts come from the dense cluster; the brute-force scan is the same size either way.",
    bodies: sparseDenseBodies(),
  },
  {
    id: "bullet",
    label: "Fast bullet → wall",
    description:
      "A 180 units/s bullet crosses a 3-unit static wall inside one 1/30 s step (6 units per step). Discrete contact is never reported; sweepPair and continuousContacts predict the impact.",
    bodies: bulletBodies(),
    bullet: { bulletId: "bullet", wallId: "wall", horizon: 0.9 },
  },
];

const LEGEND: readonly LegendItem[] = [
  { label: "Dynamic body", color: theme.accent, shape: "square" },
  { label: "Static body", color: theme.muted, shape: "square" },
  { label: "Candidate pair", color: theme.accent, shape: "line" },
  { label: "Contact + normal", color: theme.bad, shape: "line" },
  { label: "AABB (x/y)", color: theme.faint, shape: "dashed" },
  { label: "Velocity", color: theme.hot, shape: "line" },
  { label: "TOI path / GJK gap", color: theme.good, shape: "dashed" },
];

const SUMMARY =
  "Place moving 2-D shapes in a top-down view, step the real CollisionWorld, and follow pairs from a broad-phase candidate link to an exact contact or GJK separation. Compare all five broad phases on the same bodies, probe one pair, and watch continuous collision catch a tunnelling bullet.";
const USE_CASES =
  "Games, robotics and motion planners all need the same first question answered cheaply: which objects could possibly be touching? A broad phase filters far-apart pairs using bounding boxes, and a narrow phase confirms the survivors with exact geometry such as GJK/EPA. When objects move fast, discrete sampling can skip right through a thin wall, so continuous collision detection queries the swept motion instead. This workbench lets you step real solver state, inspect candidate versus confirmed pairs, drag bodies and add new ones, and see why a broad-phase bound is conservative rather than exact and why fast bodies need swept queries.";

const STAGE_NOTE =
  "Real solver data: body positions/shapes, AABBs, candidatePairs(), contacts(), narrowPhase(), test(), distance(), sweepPair(), continuousContacts(), step(), setPosition(), add() and remove(). Drawn on top is a top-down x/y projection: spheres are 3-D spheres and boxes are shallow 3-D boxes, all centred at z = 0. Candidate links join body centres and contact normals are drawn as arrows. All five broad phases return exact AABB-overlap pairs, so they give the same candidate count on the same state; the phase table's refresh time is measured live on the current bodies.";

const STYLES = `
.c8-phase { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 10.5px; table-layout: fixed; }
.c8-phase th, .c8-phase td { padding: 2px 4px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
.c8-phase th:first-child, .c8-phase td:first-child { text-align: left; width: 46%; }
.c8-phase tr.is-current td { color: var(--accent); font-weight: 700; }
.c8-note { margin: 5px 0 0; color: var(--muted); font-size: 10.5px; line-height: 1.45; overflow-wrap: anywhere; }
`;

function fmt(value: number, digits = 2): string {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function pairKey(a: string, b: string): string {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

function phaseInfo(kind: BroadPhaseKind): PhaseDef {
  return PHASES.find((phase) => phase.id === kind) ?? DEFAULT_PHASE_INFO;
}

function presetInfo(id: string): PresetDef {
  return PRESETS.find((preset) => preset.id === id) ?? (PRESETS[0] as PresetDef);
}

function specToInput(spec: BodySpec): BodyInput {
  const shape: CollisionShape =
    spec.shape === "circle"
      ? { type: "sphere", radius: spec.r ?? 3 }
      : { type: "box", halfExtents: [(spec.w ?? 8) / 2, (spec.h ?? 6) / 2, 8] };
  const angle = spec.angle ?? 0;
  const input: BodyInput = {
    id: spec.id,
    shape,
    position: [spec.x, spec.y, 0],
    velocity: [spec.vx, spec.vy, 0],
    isStatic: spec.isStatic ?? false,
  };
  return angle === 0 ? input : { ...input, rotation: quatFromEuler([0, 0, angle]) };
}

function addSnapshot(target: CollisionWorld, bodies: readonly CollisionBody[]): void {
  for (const body of bodies) {
    target.add({
      id: body.id,
      shape: body.shape,
      position: body.position,
      velocity: body.velocity,
      rotation: body.rotation,
      angularVelocity: body.angularVelocity,
      isStatic: body.isStatic,
    });
  }
}

function buildWorld(preset: PresetDef, phase: BroadPhaseKind): CollisionWorld {
  const next = new CollisionWorld({ broadPhase: phase });
  for (const spec of preset.bodies) next.add(specToInput(spec));
  return next;
}

function shapeLabel(body: CollisionBody): string {
  const shape = body.shape;
  switch (shape.type) {
    case "box":
      return `box ${fmt(shape.halfExtents[0] * 2, 1)}×${fmt(shape.halfExtents[1] * 2, 1)}`;
    case "sphere":
      return `circle r${fmt(shape.radius, 1)}`;
    case "capsule":
      return `capsule r${fmt(shape.radius, 1)}`;
    case "convex":
      return `convex (${shape.vertices.length} v)`;
    case "triangle":
      return "triangle";
    default:
      return "mesh";
  }
}

function addArrow(
  parent: SVGElement,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  width: number,
): void {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const length = Math.hypot(dx, dy);
  if (!(length > 0.75)) return;
  const ux = dx / length;
  const uy = dy / length;
  parent.append(
    svgEl("line", {
      x1,
      y1,
      x2,
      y2,
      stroke: color,
      "stroke-width": width,
      "stroke-linecap": "round",
    }),
  );
  const head = clamp(length * 0.45, 4.5, 10);
  const baseX = x2 - ux * head;
  const baseY = y2 - uy * head;
  const wing = head * 0.45;
  const nx = -uy;
  const ny = ux;
  parent.append(
    svgEl("polygon", {
      points: `${x2},${y2} ${baseX + nx * wing},${baseY + ny * wing} ${baseX - nx * wing},${baseY - ny * wing}`,
      fill: color,
    }),
  );
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountCollision(host: HTMLElement) {
  let world: CollisionWorld;
  let stage: StageHandle;
  let ticker: Ticker | null = null;
  let currentPresetId: string = PRESETS[0].id;
  let currentPhase: BroadPhaseKind = DEFAULT_PHASE;
  let selectedA: string | null = null;
  let selectedB: string | null = null;
  let cycleIndex = -1;
  let playing = false;
  let speed = 1;
  let accumulator = 0;
  let lastContinuous: ContinuousContact | null = null;
  let dragging: { id: string; moved: boolean; lastX: number; lastY: number } | null = null;
  let candidatesNow: Array<[string, string]> = [];
  let contactsNow: Contact[] = [];
  let phaseRows: PhaseRow[] = [];
  let phaseRowsFrame = -1;
  let lastPhaseAt = -Number.MAX_VALUE;
  let nextAdded = 1;
  let addKind: "box" | "circle" = "box";
  let scenarioNote: HTMLElement | null = null;
  let messageEl: HTMLElement | null = null;
  let removeButton: HTMLButtonElement | null = null;
  let sizeInput: HTMLInputElement | null = null;
  let xInput: HTMLInputElement | null = null;
  let yInput: HTMLInputElement | null = null;
  let vxInput: HTMLInputElement | null = null;
  let vyInput: HTMLInputElement | null = null;

  const wb = createWorkbench(host, {
    code: "A8",
    name: "Collision Detection",
    tagline: "Broad-phase filters, narrow-phase tests, confirmed contacts.",
    summary: SUMMARY,
    useCases: USE_CASES,
    solver: "CollisionWorld",
    stageTitle: "Top-down x/y view",
    stageAside: "—",
    stageNote: STAGE_NOTE,
    statsTitle: "Solver state",
    inspectorTitle: "Bodies",
    inspectorAside: "",
    logTitle: "Collision log",
    logCap: 180,
    transport: {
      label: "Discrete steps · fixed dt 1/30 s",
      initialSpeed: 1,
      onPlay: () => startPlayback(),
      onPause: () => stopPlayback(),
      onStep: () => manualStep(),
      onReset: () => resetAll(),
      onSpeed: (value) => changeSpeed(value),
    },
    legend: LEGEND,
  });

  const styleEl = htmlEl("style", { text: STYLES, attrs: { "data-app": "collision" } });
  document.head.append(styleEl);
  wb.addCleanup(() => styleEl.remove());

  ticker = createTicker(onTick, TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* ---------------------------------------------------------------------- */
  /* Controls                                                                */
  /* ---------------------------------------------------------------------- */

  const presetBar = createToolbar({ ariaLabel: "Preset and broad phase" });
  wb.tools.append(presetBar.element);
  presetBar.select(
    "Preset",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    currentPresetId,
    (value) => loadPreset(value, true),
  );
  presetBar.select(
    "Broad phase",
    PHASES.map((phase) => ({ label: phase.label, value: phase.id })),
    currentPhase,
    (value) => switchPhase(value as BroadPhaseKind),
  );

  const probeBar = createToolbar({ ariaLabel: "Pair probe" });
  wb.tools.append(probeBar.element);
  probeBar.button("Cycle candidate pair", () => cyclePair(), {
    title: "Step through solver.candidatePairs() at the current state",
  });
  probeBar.button("Clear selection", () => {
    selectedA = null;
    selectedB = null;
    cycleIndex = -1;
    render();
  });
  removeButton = probeBar.button("Remove selected", () => removeSelected(), {
    tone: "bad",
    title: "solver.remove() the selected body",
  });

  const addBar = createToolbar({ ariaLabel: "Add a body" });
  wb.tools.append(addBar.element);
  addBar.select(
    "Shape",
    [
      { label: "Box", value: "box" },
      { label: "Circle", value: "circle" },
    ],
    "box",
    (value) => {
      addKind = value === "circle" ? "circle" : "box";
      if (sizeInput && (sizeInput.value === "10x8" || sizeInput.value === "r=4")) {
        sizeInput.value = addKind === "circle" ? "r=4" : "10x8";
      }
    },
  );
  sizeInput = addBar.text("Size", {
    value: "10x8",
    placeholder: "10x8 or r=4",
    width: "78px",
    onInput: () => {},
  });
  xInput = addBar.text("X", { value: "80", inputMode: "decimal", width: "56px", onInput: () => {} });
  yInput = addBar.text("Y", { value: "45", inputMode: "decimal", width: "56px", onInput: () => {} });
  vxInput = addBar.text("VX", { value: "0", inputMode: "decimal", width: "56px", onInput: () => {} });
  vyInput = addBar.text("VY", { value: "0", inputMode: "decimal", width: "56px", onInput: () => {} });
  addBar.button("Add dynamic", () => addBody(false), {
    primary: true,
    title: "solver.add(): integrated by every step",
  });
  addBar.button("Add static", () => addBody(true), {
    title: "solver.add({ isStatic: true }): fixed in place",
  });

  scenarioNote = htmlEl("p", { className: "wb-hint", text: PRESETS[0].description });
  const hint = htmlEl("p", {
    className: "wb-hint",
    text: "Click one body, then another (or a candidate link / contact marker) to probe that pair; drag a body to move it with setPosition(). Step runs solver.step(1/30 s). The arena is 160×90 units.",
  });
  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(scenarioNote, hint, messageEl);

  stage = createStage(wb.stageHost, {
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    padding: STAGE_PADDING,
    world: WORLD,
    grid: { step: 20, xAxis: true, yAxis: true },
    ariaLabel: "Top-down collision stage with bodies, AABBs, velocity arrows, candidate pair links and contacts",
  });
  wb.addCleanup(() => stage.dispose());

  /* ---------------------------------------------------------------------- */
  /* Small helpers                                                           */
  /* ---------------------------------------------------------------------- */

  function showMessage(text: string, tone: Tone = "muted"): void {
    if (!messageEl) return;
    messageEl.textContent = text;
    messageEl.className = `wb-msg wb-tone-${tone}`;
    messageEl.hidden = false;
  }

  function validateSelection(): void {
    if (selectedA !== null && !world.has(selectedA)) selectedA = null;
    if (selectedB !== null && (!world.has(selectedB) || selectedB === selectedA)) {
      selectedB = null;
    }
    if (selectedA === null) selectedB = null;
  }

  function refreshPhaseRows(force: boolean): void {
    const now = performance.now();
    if (!force && now - lastPhaseAt < PHASE_REFRESH_MS) return;
    lastPhaseAt = now;
    try {
      const snapshot = world.toArray();
      const nextRows: PhaseRow[] = [];
      for (const phase of PHASES) {
        let candidates = -1;
        let averageUs = Number.NaN;
        const probeWorld = new CollisionWorld({ broadPhase: phase.id });
        addSnapshot(probeWorld, snapshot);
        try {
          candidates = probeWorld.candidatePairs().length;
          const repeats = 2000;
          const started = performance.now();
          for (let repeat = 0; repeat < repeats; repeat += 1) {
            probeWorld.candidatePairs();
          }
          averageUs = ((performance.now() - started) / repeats) * 1000;
        } catch {
          averageUs = Number.NaN;
        }
        nextRows.push({ kind: phase.id, candidates, us: averageUs });
      }
      phaseRows = nextRows;
      phaseRowsFrame = world.frame;
    } catch (error) {
      wb.log.append(`phase comparison failed: ${errorMessage(error)}`, "bad");
    }
  }

  function buildProbe(aId: string, bId: string): Probe | null {
    const a = world.get(aId);
    const b = world.get(bId);
    if (!a || !b) return null;
    let contact: Contact | null = null;
    let test = false;
    let distance = Number.NaN;
    let gap: GjkResult | null = null;
    let sweep: ContinuousHit | null = null;
    try {
      contact = world.narrowPhase(a, b);
    } catch {
      contact = null;
    }
    try {
      test = world.test(a, b);
    } catch {
      test = false;
    }
    try {
      distance = world.distance(a, b);
    } catch {
      distance = Number.NaN;
    }
    if (a.shape.type !== "mesh" && b.shape.type !== "mesh") {
      try {
        gap = gjkDistance(a.shape, a.position, a.rotation, b.shape, b.position, b.rotation, world.tolerance);
      } catch {
        gap = null;
      }
    }
    try {
      sweep = world.sweepPair(a, b, 2);
    } catch {
      sweep = null;
    }
    const candidate = candidatesNow.some(
      ([x, y]) => (x === aId && y === bId) || (x === bId && y === aId),
    );
    return { a: aId, b: bId, candidate, contact, test, distance, gap, sweep };
  }

  function logPair(a: string, b: string): void {
    try {
      const contact = world.narrowPhase(a, b);
      const candidate = candidatesNow.some(
        ([x, y]) => (x === a && y === b) || (x === b && y === a),
      );
      if (contact) {
        wb.log.append(
          `pair ${a} ↔ ${b}${candidate ? "" : " (not a candidate)"}: contact · depth ${fmt(
            contact.depth,
            3,
          )} · normal (${fmt(contact.normal[0], 2)}, ${fmt(contact.normal[1], 2)}) · point (${fmt(
            contact.point[0],
            2,
          )}, ${fmt(contact.point[1], 2)})`,
          "accent",
        );
      } else {
        let distance = Number.NaN;
        try {
          distance = world.distance(a, b);
        } catch {
          distance = Number.NaN;
        }
        wb.log.append(
          `pair ${a} ↔ ${b}${candidate ? "" : " (not a candidate)"}: narrowPhase() null · GJK distance ${fmt(
            distance,
            3,
          )}`,
          "accent",
        );
      }
    } catch (error) {
      wb.log.append(`probe ${a} ↔ ${b} failed: ${errorMessage(error)}`, "bad");
    }
  }

  function chooseBody(id: string): void {
    if (!world.has(id)) return;
    if (selectedA === null) {
      selectedA = id;
      selectedB = null;
    } else if (selectedA === id) {
      selectedB = null;
    } else if (selectedB === null) {
      selectedB = id;
    } else {
      selectedA = id;
      selectedB = null;
    }
    cycleIndex = -1;
    if (selectedB !== null) logPair(selectedA as string, selectedB);
    else wb.log.append(`selected body ${id} · click another body or candidate link for a pair test`, "muted");
    render();
  }

  function setPair(a: string, b: string): void {
    if (a === b || !world.has(a) || !world.has(b)) return;
    selectedA = a;
    selectedB = b;
    cycleIndex = -1;
    logPair(a, b);
    render();
  }

  function cyclePair(): void {
    if (playing) pausePlayback();
    let pairs: Array<[string, string]> = [];
    try {
      pairs = world.candidatePairs();
    } catch (error) {
      showMessage(`candidatePairs() failed — ${errorMessage(error)}`, "bad");
      return;
    }
    if (pairs.length === 0) {
      showMessage("No candidate pairs at this state — step the simulation or try another preset.", "muted");
      return;
    }
    cycleIndex = (cycleIndex + 1) % pairs.length;
    const pair = pairs[cycleIndex];
    if (!pair) return;
    selectedA = pair[0];
    selectedB = pair[1];
    logPair(pair[0], pair[1]);
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Simulation transport                                                    */
  /* ---------------------------------------------------------------------- */

  function stepOnce(): void {
    const preset = presetInfo(currentPresetId);
    if (preset.bullet && world.has(preset.bullet.bulletId) && world.has(preset.bullet.wallId)) {
      try {
        const hits = world.continuousContacts(DT);
        const meta = preset.bullet;
        const hit = hits.find(
          (candidate) =>
            (candidate.a === meta.bulletId && candidate.b === meta.wallId) ||
            (candidate.a === meta.wallId && candidate.b === meta.bulletId),
        );
        if (hit) lastContinuous = { ...hit };
      } catch (error) {
        wb.log.append(`continuousContacts(${DT.toFixed(4)}) failed: ${errorMessage(error)}`, "bad");
      }
    }
    world.step(DT);
    validateSelection();
  }

  function onTick(): void {
    if (!playing) return;
    accumulator += (speed * (TICK_MS / 1000)) / DT;
    let steps = 0;
    try {
      while (accumulator >= 1 - 1e-9 && steps < MAX_STEPS_PER_TICK) {
        accumulator -= 1;
        stepOnce();
        steps += 1;
      }
    } catch (error) {
      pausePlayback();
      showMessage(`Simulation failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`step failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    if (steps > 0) render();
  }

  function startPlayback(): void {
    playing = true;
    accumulator = 0;
    ticker?.start();
    wb.log.append(
      `play · fixed dt ${DT.toFixed(4)} s · ${fmt(30 * speed, 0)} solver steps/s at ${speed}×`,
      "accent",
    );
    render();
  }

  function pausePlayback(): void {
    playing = false;
    accumulator = 0;
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function stopPlayback(): void {
    if (!playing) return;
    pausePlayback();
    wb.log.append(`pause · frame ${world.frame} · t = ${fmt(world.time, 3)} s`, "muted");
    refreshPhaseRows(true);
    render();
  }

  function manualStep(): void {
    if (playing) {
      pausePlayback();
      wb.log.append("paused for a manual step", "muted");
    }
    try {
      stepOnce();
      const contacts = world.contacts();
      const preset = presetInfo(currentPresetId);
      let suffix = "";
      if (preset.bullet && lastContinuous) {
        suffix = ` · last continuousContacts(1/30 s): ${lastContinuous.a} ↔ ${lastContinuous.b} at t = ${fmt(
          lastContinuous.time,
          4,
        )} s`;
      }
      wb.log.append(
        `step ${world.frame} · t = ${fmt(world.time, 3)} s · candidates ${world.candidateCount} · contacts ${contacts.length}${suffix}`,
        "muted",
      );
      refreshPhaseRows(true);
      render();
    } catch (error) {
      pausePlayback();
      showMessage(`Step failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`step failed: ${errorMessage(error)}`, "bad");
      render();
    }
  }

  function changeSpeed(value: number): void {
    speed = value;
    accumulator = 0;
    wb.log.append(
      `speed ${fmt(value, 1)}× · ${fmt(30 * value, 0)} solver steps/s · fixed dt ${DT.toFixed(4)} s`,
      "muted",
    );
    render();
  }

  function resetAll(): void {
    pausePlayback();
    loadPreset(currentPresetId, false);
    wb.log.append(
      `reset · preset "${presetInfo(currentPresetId).label}" restored · frame 0 · broad phase ${
        phaseInfo(currentPhase).label
      }`,
      "muted",
    );
    showMessage(`Reset to ${presetInfo(currentPresetId).label} at frame 0.`, "muted");
  }

  function loadPreset(id: string, announce: boolean): void {
    pausePlayback();
    const preset = presetInfo(id);
    currentPresetId = preset.id;
    selectedA = null;
    selectedB = null;
    cycleIndex = -1;
    accumulator = 0;
    lastContinuous = null;
    dragging = null;
    try {
      world = buildWorld(preset, currentPhase);
    } catch (error) {
      showMessage(`Could not build "${preset.label}" — ${errorMessage(error)}`, "bad");
      wb.log.append(`preset "${preset.label}" failed: ${errorMessage(error)}`, "bad");
      return;
    }
    if (scenarioNote) scenarioNote.textContent = preset.description;
    refreshPhaseRows(true);
    if (announce) {
      wb.log.append(
        `loaded preset "${preset.label}" · ${preset.bodies.length} bodies · broad phase ${
          phaseInfo(currentPhase).label
        } · frame 0`,
        "accent",
      );
      if (phaseRows.length > 0) {
        wb.log.append(
          `phase candidates on this state · ${phaseRows
            .map((row) => `${phaseInfo(row.kind).short} ${row.candidates}`)
            .join(" · ")} (all five are exact AABB filters)`,
          "muted",
        );
      }
      showMessage(`Loaded ${preset.label} · ${preset.bodies.length} bodies.`, "accent");
    }
    render();
  }

  function validateWorld(context: string): void {
    try {
      const result = world.validate();
      if (result === true) {
        wb.log.append(`validate() after ${context}: true`, "muted");
      } else {
        wb.log.append(`validate() after ${context}: ${result}`, "bad");
        showMessage(`World validation reported a problem after ${context}: ${result}`, "bad");
      }
    } catch (error) {
      wb.log.append(`validate() after ${context} failed: ${errorMessage(error)}`, "bad");
    }
  }

  function switchPhase(next: BroadPhaseKind): void {
    if (next === currentPhase) return;
    pausePlayback();
    try {
      const snapshot = world.toArray();
      const nextWorld = new CollisionWorld({ broadPhase: next });
      addSnapshot(nextWorld, snapshot);
      const before = world.candidateCount;
      currentPhase = next;
      world = nextWorld;
      lastContinuous = null;
      cycleIndex = -1;
      validateSelection();
      const after = world.candidatePairs().length;
      refreshPhaseRows(true);
      validateWorld(`switch to ${phaseInfo(next).label}`);
      const row = phaseRows.find((candidate) => candidate.kind === next);
      const refreshText = row ? fmt(row.us, 1) : "—";
      showMessage(
        `Broad phase → ${phaseInfo(next).label}: ${after} candidates (was ${before}); measured avg refresh ${refreshText} µs. Solver time/frame restart at 0.`,
        "accent",
      );
      wb.log.append(
        `broad phase → ${phaseInfo(next).label} · rebuilt ${snapshot.length} bodies · candidates ${after} (previous phase ${before}) · solver time/frame reset · measured avg refresh ${refreshText} µs · note: all phases are exact AABB filters, so candidate sets match`,
        "accent",
      );
      render();
    } catch (error) {
      showMessage(`Broad-phase switch failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`broad-phase switch to ${next} failed: ${errorMessage(error)}`, "bad");
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Editing                                                                 */
  /* ---------------------------------------------------------------------- */

  function readNumber(input: HTMLInputElement | null, name: string): number {
    const raw = input ? input.value.trim() : "";
    const value = Number(raw);
    if (raw.length === 0 || !Number.isFinite(value)) {
      throw new Error(`${name} must be a finite number (got "${raw || "empty"}")`);
    }
    return value;
  }

  function addBody(isStatic: boolean): void {
    if (playing) pausePlayback();
    try {
      const x = readNumber(xInput, "X");
      const y = readNumber(yInput, "Y");
      const vx = readNumber(vxInput, "VX");
      const vy = readNumber(vyInput, "VY");
      if (x < 0 || x > WORLD.width || y < 0 || y > WORLD.height) {
        throw new Error(`position (${fmt(x, 1)}, ${fmt(y, 1)}) must lie inside the 160×90 arena`);
      }
      if (Math.hypot(vx, vy) > 400) throw new Error("speed must be at most 400 units/s");
      const size = sizeInput ? sizeInput.value.trim().toLowerCase().replace(/×/g, "x") : "";
      let shape: CollisionShape;
      let sizeText: string;
      if (addKind === "circle") {
        const radius = Number(size.replace(/^r\s*=\s*/, ""));
        if (!Number.isFinite(radius) || radius <= 0 || radius > 45) {
          throw new Error('circle size must be a radius > 0 and ≤ 45, for example "r=4"');
        }
        shape = { type: "sphere", radius };
        sizeText = `r${fmt(radius, 2)}`;
      } else {
        const parts = size
          .split(/[x,\s]+/)
          .filter((part) => part.length > 0)
          .map(Number);
        if (parts.length !== 2 || parts.some((value) => !Number.isFinite(value) || value <= 0)) {
          throw new Error('box size must be two positive numbers, for example "10x8"');
        }
        const [w, h] = parts as [number, number];
        if (w > 100 || h > 80) throw new Error("box dimensions must be at most 100×80");
        shape = { type: "box", halfExtents: [w / 2, h / 2, 8] };
        sizeText = `${fmt(w, 1)}×${fmt(h, 1)}`;
      }
      let id = `added-${nextAdded}`;
      while (world.has(id)) {
        nextAdded += 1;
        id = `added-${nextAdded}`;
      }
      nextAdded += 1;
      const body = world.add({
        id,
        shape,
        position: [x, y, 0],
        velocity: [vx, vy, 0],
        isStatic,
      });
      selectedA = body.id;
      selectedB = null;
      cycleIndex = -1;
      refreshPhaseRows(true);
      validateWorld(`add(${id})`);
      render();
      showMessage(
        `Added ${id} · ${addKind} ${sizeText} at (${fmt(x, 1)}, ${fmt(y, 1)}) · ${
          isStatic ? "static" : "dynamic"
        }.`,
        "good",
      );
      wb.log.append(
        `add(${id}) · ${addKind} ${sizeText} · pos (${fmt(x, 2)}, ${fmt(y, 2)}) · vel (${fmt(
          vx,
          1,
        )}, ${fmt(vy, 1)}) · ${isStatic ? "static" : "dynamic"}`,
        "accent",
      );
    } catch (error) {
      showMessage(`Add failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`add failed: ${errorMessage(error)}`, "bad");
    }
  }

  function removeSelected(): void {
    if (selectedA === null) {
      showMessage("Select a body on the stage or in the table first.", "muted");
      return;
    }
    if (playing) pausePlayback();
    const id = selectedA;
    try {
      const removed = world.remove(id);
      if (!removed) throw new Error(`solver.remove(${id}) returned false`);
      selectedA = null;
      selectedB = null;
      cycleIndex = -1;
      lastContinuous = null;
      refreshPhaseRows(true);
      validateWorld(`remove(${id})`);
      render();
      showMessage(`Removed ${id} · ${world.toArray().length} bodies remain.`, "good");
      wb.log.append(`remove(${id}) → true · ${world.toArray().length} bodies remain`, "accent");
    } catch (error) {
      showMessage(`Remove failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`remove(${id}) failed: ${errorMessage(error)}`, "bad");
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Pointer dragging                                                        */
  /* ---------------------------------------------------------------------- */

  function pointerToWorld(event: PointerEvent): { x: number; y: number } | null {
    try {
      const ctm = stage.svg.getScreenCTM();
      if (!ctm) return null;
      const point = stage.svg.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const local = point.matrixTransform(ctm.inverse());
      return stage.fromPx(local.x, local.y);
    } catch {
      return null;
    }
  }

  function onBodyPointerDown(event: PointerEvent, id: string): void {
    event.preventDefault();
    event.stopPropagation();
    if (playing) pausePlayback();
    chooseBody(id);
    if (!world.has(id)) return;
    const body = world.get(id);
    if (!body) return;
    dragging = { id, moved: false, lastX: body.position[0], lastY: body.position[1] };
  }

  function onWindowPointerMove(event: PointerEvent): void {
    if (!dragging) return;
    const position = pointerToWorld(event);
    if (!position) return;
    const x = clamp(position.x, 0, WORLD.width);
    const y = clamp(position.y, 0, WORLD.height);
    if (Math.abs(x - dragging.lastX) < 1e-9 && Math.abs(y - dragging.lastY) < 1e-9) return;
    dragging.moved = true;
    dragging.lastX = x;
    dragging.lastY = y;
    try {
      world.setPosition(dragging.id, [x, y, 0]);
    } catch (error) {
      wb.log.append(`setPosition(${dragging.id}) failed: ${errorMessage(error)}`, "bad");
      return;
    }
    render();
  }

  function onWindowPointerUp(): void {
    if (!dragging) return;
    const finished = dragging;
    dragging = null;
    if (!finished.moved) return;
    lastContinuous = null;
    refreshPhaseRows(true);
    const body = world.get(finished.id);
    const where = body
      ? `(${fmt(body.position[0], 2)}, ${fmt(body.position[1], 2)})`
      : "(removed)";
    wb.log.append(`setPosition(${finished.id}, ${where}) · drag ended`, "accent");
    validateWorld(`setPosition(${finished.id})`);
    render();
  }

  window.addEventListener("pointermove", onWindowPointerMove);
  window.addEventListener("pointerup", onWindowPointerUp);
  window.addEventListener("pointercancel", onWindowPointerUp);
  wb.addCleanup(() => {
    window.removeEventListener("pointermove", onWindowPointerMove);
    window.removeEventListener("pointerup", onWindowPointerUp);
    window.removeEventListener("pointercancel", onWindowPointerUp);
  });

  wb.inspector.tableHost.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const row = target.closest("tr[data-row-id]");
    if (!(row instanceof HTMLTableRowElement) || !row.dataset.rowId) return;
    if (playing) pausePlayback();
    chooseBody(row.dataset.rowId);
  });

  /* ---------------------------------------------------------------------- */
  /* Stage drawing                                                           */
  /* ---------------------------------------------------------------------- */

  function drawStage(
    preset: PresetDef,
    bodies: readonly CollisionBody[],
    probe: Probe | null,
    bulletHit: ContinuousHit | null,
  ): void {
    stage.clear();
    const pairLayer = stage.layer("pairs");
    const aabbLayer = stage.layer("aabb");
    const bodyLayer = stage.layer("bodies");
    const arrowLayer = stage.layer("arrows");
    const contactLayer = stage.layer("contacts");
    const overlayLayer = stage.layer("continuous");
    const labelLayer = stage.layer("labels");
    aabbLayer.setAttribute("pointer-events", "none");
    arrowLayer.setAttribute("pointer-events", "none");
    overlayLayer.setAttribute("pointer-events", "none");
    labelLayer.setAttribute("pointer-events", "none");
    const bodiesById = new Map<string, CollisionBody>();
    for (const body of bodies) bodiesById.set(body.id, body);
    const selectedKey =
      selectedA !== null && selectedB !== null ? pairKey(selectedA, selectedB) : null;

    /* Candidate pair links (thin) with a wide invisible hit stroke. */
    for (const [idA, idB] of candidatesNow) {
      const a = bodiesById.get(idA);
      const b = bodiesById.get(idB);
      if (!a || !b) continue;
      const aCenter = stage.toPx(a.position[0], a.position[1]);
      const bCenter = stage.toPx(b.position[0], b.position[1]);
      const active = selectedKey === pairKey(idA, idB);
      const group = svgEl("g", { style: "cursor: pointer" });
      const title = svgEl("title");
      title.textContent = `broad-phase candidate ${idA} ↔ ${idB}`;
      group.append(title);
      group.append(
        svgEl("line", {
          x1: aCenter.x,
          y1: aCenter.y,
          x2: bCenter.x,
          y2: bCenter.y,
          stroke: active ? theme.text : theme.accent,
          "stroke-width": active ? 2.2 : 1,
          opacity: active ? 0.95 : 0.42,
        }),
      );
      group.append(
        svgEl("line", {
          x1: aCenter.x,
          y1: aCenter.y,
          x2: bCenter.x,
          y2: bCenter.y,
          stroke: "rgba(0, 0, 0, 0.001)",
          "stroke-width": 12,
          "pointer-events": "stroke",
        }),
      );
      group.addEventListener("click", (event) => {
        event.stopPropagation();
        setPair(idA, idB);
      });
      pairLayer.append(group);
    }

    /* AABBs. */
    for (const body of bodies) {
      const selected = body.id === selectedA || body.id === selectedB;
      const p1 = stage.toPx(body.aabb.min[0], body.aabb.min[1]);
      const p2 = stage.toPx(body.aabb.max[0], body.aabb.max[1]);
      aabbLayer.append(
        svgEl("rect", {
          x: Math.min(p1.x, p2.x),
          y: Math.min(p1.y, p2.y),
          width: Math.max(1, Math.abs(p2.x - p1.x)),
          height: Math.max(1, Math.abs(p2.y - p1.y)),
          fill: "none",
          stroke: selected ? theme.accent : theme.faint,
          "stroke-width": selected ? 1.4 : 1,
          "stroke-dasharray": "3 3",
          opacity: selected ? 0.95 : 0.7,
        }),
      );
    }

    /* Bodies. */
    for (const body of bodies) {
      const isA = body.id === selectedA;
      const isB = body.id === selectedB;
      const selected = isA || isB;
      const staticBody = body.isStatic;
      const fill = staticBody
        ? "rgba(147, 161, 177, 0.10)"
        : isA
          ? "rgba(76, 194, 255, 0.28)"
          : "rgba(76, 194, 255, 0.13)";
      const stroke = isA ? theme.text : isB ? theme.hot : staticBody ? theme.muted : theme.accent;
      const strokeWidth = selected ? 2.6 : 1.5;
      const center = stage.toPx(body.position[0], body.position[1]);
      const group = svgEl("g", { style: "cursor: grab" });
      const title = svgEl("title");
      title.textContent = `${body.id} · ${shapeLabel(body)} · pos (${fmt(body.position[0], 2)}, ${fmt(
        body.position[1],
        2,
      )}) · vel (${fmt(body.velocity[0], 1)}, ${fmt(body.velocity[1], 1)}) · ${
        body.isStatic ? "static" : "dynamic"
      }`;
      group.append(title);

      if (body.shape.type === "box") {
        const hx = body.shape.halfExtents[0];
        const hy = body.shape.halfExtents[1];
        const corners: Array<{ x: number; y: number }> = [
          [-hx, -hy],
          [hx, -hy],
          [hx, hy],
          [-hx, hy],
        ].map(([lx = 0, ly = 0]) => {
          const rotated = rotateVec3(body.rotation, [lx, ly, 0]);
          return stage.toPx(body.position[0] + rotated[0], body.position[1] + rotated[1]);
        });
        group.append(
          svgEl("polygon", {
            points: corners.map((corner) => `${corner.x},${corner.y}`).join(" "),
            fill,
            stroke,
            "stroke-width": strokeWidth,
            "stroke-linejoin": "round",
          }),
        );
        const axis = rotateVec3(body.rotation, [hx, 0, 0]);
        const tip = stage.toPx(body.position[0] + axis[0], body.position[1] + axis[1]);
        group.append(
          svgEl("line", {
            x1: center.x,
            y1: center.y,
            x2: tip.x,
            y2: tip.y,
            stroke,
            "stroke-width": 1,
            opacity: 0.72,
          }),
        );
      } else if (body.shape.type === "sphere") {
        const radius = body.shape.radius;
        const rx = Math.abs(stage.sx(body.position[0] + radius) - stage.sx(body.position[0]));
        const ry = Math.abs(stage.sy(body.position[1] + radius) - stage.sy(body.position[1]));
        group.append(
          svgEl("ellipse", {
            cx: center.x,
            cy: center.y,
            rx: Math.max(1, rx),
            ry: Math.max(1, ry),
            fill,
            stroke,
            "stroke-width": strokeWidth,
          }),
        );
        const axis = rotateVec3(body.rotation, [radius, 0, 0]);
        const tipDir = stage.toPx(body.position[0] + axis[0], body.position[1] + axis[1]);
        group.append(
          svgEl("line", {
            x1: center.x,
            y1: center.y,
            x2: tipDir.x,
            y2: tipDir.y,
            stroke,
            "stroke-width": 1,
            opacity: 0.55,
          }),
        );
      } else {
        group.append(
          svgEl("circle", {
            cx: center.x,
            cy: center.y,
            r: 5,
            fill,
            stroke,
            "stroke-width": strokeWidth,
          }),
        );
      }

      if (selected) {
        group.append(
          svgEl("circle", {
            cx: center.x,
            cy: center.y,
            r: 20,
            fill: "none",
            stroke: isA ? theme.text : theme.hot,
            "stroke-width": 1,
            "stroke-dasharray": "3 3",
            opacity: 0.8,
          }),
        );
      }
      group.addEventListener("pointerdown", (event) => onBodyPointerDown(event, body.id));
      bodyLayer.append(group);
    }

    /* Velocity arrows. */
    for (const body of bodies) {
      if (body.isStatic) continue;
      const [vx, vy] = body.velocity;
      const speedValue = Math.hypot(vx, vy);
      if (!(speedValue > 0.05)) continue;
      const worldLength = clamp(speedValue * 0.6, 4, 26);
      const center = stage.toPx(body.position[0], body.position[1]);
      const end = stage.toPx(
        body.position[0] + (vx / speedValue) * worldLength,
        body.position[1] + (vy / speedValue) * worldLength,
      );
      const selected = body.id === selectedA || body.id === selectedB;
      addArrow(arrowLayer, center.x, center.y, end.x, end.y, theme.hot, selected ? 2.2 : 1.5);
    }

    /* Contacts: thick links, markers and normals. */
    for (const contact of contactsNow) {
      const a = bodiesById.get(contact.a);
      const b = bodiesById.get(contact.b);
      const point = stage.toPx(contact.point[0], contact.point[1]);
      const group = svgEl("g", { style: "cursor: pointer" });
      const title = svgEl("title");
      title.textContent = `contact ${contact.a} ↔ ${contact.b} · depth ${fmt(contact.depth, 3)} · normal (${fmt(
        contact.normal[0],
        2,
      )}, ${fmt(contact.normal[1], 2)})`;
      group.append(title);
      if (a && b) {
        const aCenter = stage.toPx(a.position[0], a.position[1]);
        const bCenter = stage.toPx(b.position[0], b.position[1]);
        group.append(
          svgEl("line", {
            x1: aCenter.x,
            y1: aCenter.y,
            x2: bCenter.x,
            y2: bCenter.y,
            stroke: theme.bad,
            "stroke-width": 3,
            "stroke-linecap": "round",
            opacity: 0.82,
          }),
        );
        group.append(
          svgEl("line", {
            x1: aCenter.x,
            y1: aCenter.y,
            x2: bCenter.x,
            y2: bCenter.y,
            stroke: "rgba(0, 0, 0, 0.001)",
            "stroke-width": 14,
            "pointer-events": "stroke",
          }),
        );
      }
      const normalEnd = stage.toPx(
        contact.point[0] + contact.normal[0] * 8,
        contact.point[1] + contact.normal[1] * 8,
      );
      addArrow(contactLayer, point.x, point.y, normalEnd.x, normalEnd.y, theme.hot, 1.5);
      group.append(
        svgEl("circle", {
          cx: point.x,
          cy: point.y,
          r: 3.4,
          fill: theme.bad,
          stroke: theme.panel,
          "stroke-width": 1.2,
        }),
      );
      if (selectedKey === pairKey(contact.a, contact.b)) {
        labelLayer.append(
          haloText(point.x, point.y + 14, `contact · depth ${fmt(contact.depth, 2)}`, {
            size: 9.5,
            fill: theme.bad,
            mono: true,
            weight: 600,
          }),
        );
      }
      group.addEventListener("click", (event) => {
        event.stopPropagation();
        setPair(contact.a, contact.b);
      });
      contactLayer.append(group);
    }

    /* Selection link and probe geometry. */
    if (probe) {
      const a = bodiesById.get(probe.a);
      const b = bodiesById.get(probe.b);
      if (a && b) {
        const aCenter = stage.toPx(a.position[0], a.position[1]);
        const bCenter = stage.toPx(b.position[0], b.position[1]);
        overlayLayer.append(
          svgEl("line", {
            x1: aCenter.x,
            y1: aCenter.y,
            x2: bCenter.x,
            y2: bCenter.y,
            stroke: probe.candidate ? theme.text : theme.hot,
            "stroke-width": 1.6,
            "stroke-dasharray": "6 4",
            opacity: 0.8,
          }),
        );
      }
      if (!probe.contact && probe.gap && probe.gap.distance > 1e-9) {
        const pointA = stage.toPx(probe.gap.pointA[0], probe.gap.pointA[1]);
        const pointB = stage.toPx(probe.gap.pointB[0], probe.gap.pointB[1]);
        overlayLayer.append(
          svgEl("line", {
            x1: pointA.x,
            y1: pointA.y,
            x2: pointB.x,
            y2: pointB.y,
            stroke: theme.good,
            "stroke-width": 1.8,
            "stroke-dasharray": "4 3",
          }),
        );
        for (const corner of [pointA, pointB]) {
          overlayLayer.append(
            svgEl("circle", {
              cx: corner.x,
              cy: corner.y,
              r: 2.6,
              fill: "none",
              stroke: theme.good,
              "stroke-width": 1.2,
            }),
          );
        }
        labelLayer.append(
          haloText(
            (pointA.x + pointB.x) / 2,
            (pointA.y + pointB.y) / 2 - 8,
            `GJK gap ${fmt(probe.distance, 2)}`,
            { size: 9.5, fill: theme.good, mono: true, weight: 600 },
          ),
        );
      }
      if (!probe.candidate) {
        const a = bodiesById.get(probe.a);
        const b = bodiesById.get(probe.b);
        if (a && b) {
          const mid = stage.toPx(
            (a.position[0] + b.position[0]) / 2,
            (a.position[1] + b.position[1]) / 2,
          );
          labelLayer.append(
            haloText(mid.x, mid.y - 12, "not a candidate", {
              size: 9,
              fill: theme.hot,
              mono: true,
            }),
          );
        }
      }
    }

    /* Continuous-collision overlay for the bullet preset. */
    const meta = preset.bullet;
    if (meta && bulletHit && bulletHit.time > 1e-9) {
      const projectile = bodiesById.get(meta.bulletId);
      if (projectile) {
        const start = stage.toPx(projectile.position[0], projectile.position[1]);
        const endX = projectile.position[0] + projectile.velocity[0] * bulletHit.time;
        const endY = projectile.position[1] + projectile.velocity[1] * bulletHit.time;
        const end = stage.toPx(endX, endY);
        overlayLayer.append(
          svgEl("line", {
            x1: start.x,
            y1: start.y,
            x2: end.x,
            y2: end.y,
            stroke: theme.good,
            "stroke-width": 1.6,
            "stroke-dasharray": "5 4",
            opacity: 0.95,
          }),
        );
        const maxSteps = Math.min(30, Math.floor(meta.horizon / DT) + 1);
        for (let stepIndex = 1; stepIndex <= maxSteps; stepIndex += 1) {
          const t = stepIndex * DT;
          const px = projectile.position[0] + projectile.velocity[0] * t;
          const py = projectile.position[1] + projectile.velocity[1] * t;
          if (px < WORLD.x || px > WORLD.width || py < WORLD.y || py > WORLD.height) break;
          const p = stage.toPx(px, py);
          overlayLayer.append(
            svgEl("circle", {
              cx: p.x,
              cy: p.y,
              r: 2.6,
              fill: "none",
              stroke: theme.good,
              "stroke-width": 1,
              opacity: 0.85,
            }),
          );
        }
        if (projectile.shape.type === "sphere") {
          const radius = projectile.shape.radius;
          overlayLayer.append(
            svgEl("ellipse", {
              cx: end.x,
              cy: end.y,
              rx: Math.abs(stage.sx(radius) - stage.sx(0)),
              ry: Math.abs(stage.sy(radius) - stage.sy(0)),
              fill: "none",
              stroke: theme.good,
              "stroke-width": 1.4,
              "stroke-dasharray": "4 3",
            }),
          );
        } else {
          overlayLayer.append(
            svgEl("circle", {
              cx: end.x,
              cy: end.y,
              r: 6,
              fill: "none",
              stroke: theme.good,
              "stroke-width": 1.4,
              "stroke-dasharray": "4 3",
            }),
          );
        }
        const hitPoint = stage.toPx(bulletHit.point[0], bulletHit.point[1]);
        overlayLayer.append(
          svgEl("circle", {
            cx: hitPoint.x,
            cy: hitPoint.y,
            r: 4.6,
            fill: "none",
            stroke: theme.good,
            "stroke-width": 1.8,
          }),
        );
        overlayLayer.append(
          svgEl("circle", {
            cx: hitPoint.x,
            cy: hitPoint.y,
            r: 1.5,
            fill: theme.good,
          }),
        );
        addArrow(
          overlayLayer,
          hitPoint.x,
          hitPoint.y,
          hitPoint.x + bulletHit.normal[0] * 14,
          hitPoint.y + bulletHit.normal[1] * 14,
          theme.hot,
          1.4,
        );
        labelLayer.append(
          haloText(end.x, end.y - 14, `TOI ${fmt(bulletHit.time, 3)} s`, {
            size: 10,
            fill: theme.good,
            mono: true,
            weight: 700,
          }),
        );
        labelLayer.append(
          haloText(hitPoint.x, hitPoint.y + 16, "predicted impact", {
            size: 9,
            fill: theme.good,
            mono: true,
            weight: 600,
          }),
        );
      }
    }

    /* Body labels on sparse scenes and always for the selected bodies. */
    for (const body of bodies) {
      const selected = body.id === selectedA || body.id === selectedB;
      if (!selected && bodies.length > 8) continue;
      const center = stage.toPx(body.position[0], body.position[1]);
      const label = body.id.length > 10 ? `${body.id.slice(0, 9)}…` : body.id;
      labelLayer.append(
        haloText(center.x, center.y, label, {
          size: selected ? 10 : 8.5,
          fill: selected ? theme.text : theme.muted,
          mono: true,
          weight: selected ? 700 : 500,
        }),
      );
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Inspector and stats                                                     */
  /* ---------------------------------------------------------------------- */

  function renderTable(bodies: readonly CollisionBody[], probe: Probe | null): void {
    const inspectorRows: InspectorKeyValue[] = [];
    if (probe) {
      inspectorRows.push({
        key: "Selected pair",
        value: `${probe.a} ↔ ${probe.b}${probe.candidate ? "" : " (not a candidate)"}`,
        tone: "accent",
      });
      inspectorRows.push({
        key: "narrowPhase()",
        value: probe.contact
          ? `contact · depth ${fmt(probe.contact.depth, 3)} · normal (${fmt(
              probe.contact.normal[0],
              2,
            )}, ${fmt(probe.contact.normal[1], 2)})`
          : "null — separated",
        tone: probe.contact ? "bad" : "muted",
      });
      inspectorRows.push({
        key: "GJK distance",
        value: probe.contact ? "0 — overlapping" : fmt(probe.distance, 3),
        tone: probe.contact ? "bad" : "good",
      });
    } else if (selectedA !== null) {
      inspectorRows.push({
        key: "Selected body",
        value: `${selectedA} · click another row/body to probe a pair`,
        tone: "accent",
      });
    }
    wb.inspector.setRows(inspectorRows);
    const rows: InspectorTableRow[] = bodies.map((body): InspectorTableRow => {
      const isA = body.id === selectedA;
      const isB = body.id === selectedB;
      return {
        id: body.id,
        cells: [
          htmlEl("code", { className: "wb-code-inline", text: body.id }),
          `${fmt(body.position[0], 1)}, ${fmt(body.position[1], 1)}`,
          shapeLabel(body),
          badge(body.isStatic ? "static" : "dynamic", body.isStatic ? "muted" : "accent"),
          `${fmt(body.velocity[0], 1)}, ${fmt(body.velocity[1], 1)}`,
        ],
        tone: isA ? "accent" : isB ? "hot" : "muted",
        highlight: isA || isB,
      };
    });
    wb.inspector.setTable(
      ["Body", "X, Y", "Shape", "Mode", "VX, VY"],
      rows,
      "No bodies — add one above or reset the preset.",
    );
    wb.inspector.setAside(
      `${bodies.length} bodies · ${candidatesNow.length} candidates · ${contactsNow.length} contacts`,
    );
  }

  function phaseTableNode(bodyCount: number): HTMLElement {
    const wrap = htmlEl("div");
    const table = htmlEl("table", { className: "c8-phase" });
    const head = htmlEl("thead");
    const headRow = htmlEl("tr");
    headRow.append(
      htmlEl("th", { text: "phase" }),
      htmlEl("th", { text: "candidates" }),
      htmlEl("th", { text: "avg refresh" }),
    );
    head.append(headRow);
    table.append(head);
    const body = htmlEl("tbody");
    for (const phase of PHASES) {
      const row = phaseRows.find((candidate) => candidate.kind === phase.id);
      const tr = htmlEl("tr", {
        className: phase.id === world.broadPhaseKind ? "is-current" : "",
      });
      tr.append(
        htmlEl("td", { text: phase.short }),
        htmlEl("td", { text: row ? String(row.candidates) : "—" }),
        htmlEl("td", { text: row ? `${row.us.toFixed(row.us < 10 ? 2 : 1)} µs` : "—" }),
      );
      body.append(tr);
    }
    table.append(body);
    wrap.append(table);
    const checks = (bodyCount * (bodyCount - 1)) / 2;
    wrap.append(
      htmlEl("p", {
        className: "c8-note",
        text: `Exact AABB filters return the same candidate set, so counts match; brute force scans all n(n−1)/2 = ${checks} pairs to get there. Internal check counts of the other phases are not exposed. Avg refresh is 2000 candidatePairs() calls per phase on the current bodies (one warm-up excluded).`,
      }),
    );
    return wrap;
  }

  function renderStats(
    preset: PresetDef,
    bodies: readonly CollisionBody[],
    probe: Probe | null,
    bulletHit: ContinuousHit | null,
  ): void {
    const total = bodies.length;
    const dynamic = bodies.filter((body) => !body.isStatic).length;
    const checks = (total * (total - 1)) / 2;
    const phase = phaseInfo(currentPhase);
    const rows: InspectorKeyValue[] = [];
    rows.push(
      {
        key: "Bodies",
        value: `${total} · ${dynamic} dynamic · ${total - dynamic} static`,
      },
      {
        key: "Frame / time",
        value: `${world.frame} · ${fmt(world.time, 3)} s (fixed dt ${DT.toFixed(4)} s)`,
        tone: "accent",
      },
      {
        key: "Broad phase",
        value: `${phase.label} (${world.broadPhaseKind}) · ${phase.note}`,
      },
      {
        key: "Candidates",
        value: `${world.candidateCount} of ${checks} AABB pairs · ${
          checks > 0 ? fmt((100 * world.candidateCount) / checks, 1) : "0.0"
        }% survive`,
        tone: "accent",
      },
      {
        key: "Contacts",
        value: `${contactsNow.length} · lastContactCount ${world.lastContactCount}`,
        tone: contactsNow.length > 0 ? "bad" : "muted",
      },
      {
        key: "Brute-force scan",
        value: `n(n−1)/2 = ${checks} pair checks every refresh`,
      },
      {
        key: `Phase comparison @ frame ${phaseRowsFrame}`,
        value: phaseTableNode(total),
      },
    );

    if (probe) {
      rows.push({
        key: "Selected pair",
        value: `${probe.a} ↔ ${probe.b} · ${
          probe.candidate ? "in candidatePairs()" : "NOT a broad-phase candidate"
        }`,
        tone: "accent",
      });
      rows.push({
        key: "test()",
        value: probe.test ? "true" : "false",
        tone: probe.test ? "good" : "muted",
      });
      rows.push({
        key: "narrowPhase()",
        value: probe.contact
          ? `contact · depth ${fmt(probe.contact.depth, 4)} · normal (${fmt(
              probe.contact.normal[0],
              2,
            )}, ${fmt(probe.contact.normal[1], 2)}) · point (${fmt(probe.contact.point[0], 2)}, ${fmt(
              probe.contact.point[1],
              2,
            )})`
          : "null — no overlap",
        tone: probe.contact ? "bad" : "muted",
      });
      rows.push({
        key: "distance()",
        value: probe.contact ? "0 — overlapping" : `${fmt(probe.distance, 4)} (GJK separation)`,
        tone: probe.contact ? "bad" : "good",
      });
      rows.push({
        key: "sweepPair(…, 2 s)",
        value: probe.sweep
          ? `t = ${fmt(probe.sweep.time, 4)} s · point (${fmt(probe.sweep.point[0], 2)}, ${fmt(
              probe.sweep.point[1],
              2,
            )}) · normal (${fmt(probe.sweep.normal[0], 2)}, ${fmt(probe.sweep.normal[1], 2)})`
          : "null — no touch within 2 s",
        tone: probe.sweep ? "hot" : "muted",
      });
    } else if (selectedA !== null) {
      rows.push({
        key: "Probe",
        value: `${selectedA} selected · click a second body or a candidate link to run narrowPhase()`,
        tone: "accent",
      });
    } else {
      rows.push({
        key: "Probe",
        value: "click a body, then another body or candidate link",
      });
    }

    if (preset.bullet) {
      const meta = preset.bullet;
      if (world.has(meta.bulletId) && world.has(meta.wallId)) {
        rows.push({
          key: `sweepPair(bullet, wall, ${meta.horizon} s)`,
          value: bulletHit
            ? bulletHit.time <= 1e-9
              ? `already touching at (${fmt(bulletHit.point[0], 2)}, ${fmt(bulletHit.point[1], 2)})`
              : `t = ${fmt(bulletHit.time, 4)} s → impact (${fmt(bulletHit.point[0], 2)}, ${fmt(
                  bulletHit.point[1],
                  2,
                )}) · normal (${fmt(bulletHit.normal[0], 2)}, ${fmt(bulletHit.normal[1], 2)})`
            : "null — no future touch inside horizon",
          tone: bulletHit ? "good" : "muted",
        });
        rows.push({
          key: "continuousContacts(1/30 s) · last step",
          value: lastContinuous
            ? `${lastContinuous.a} ↔ ${lastContinuous.b} · t = ${fmt(lastContinuous.time, 4)} s · point (${fmt(
                lastContinuous.point[0],
                2,
              )}, ${fmt(lastContinuous.point[1], 2)})`
            : "none reported for the last step",
          tone: lastContinuous ? "hot" : "muted",
        });
        const bullet = world.get(meta.bulletId);
        const wall = world.get(meta.wallId);
        const discrete = contactsNow.some(
          (contact) =>
            (contact.a === meta.bulletId && contact.b === meta.wallId) ||
            (contact.a === meta.wallId && contact.b === meta.bulletId),
        );
        const stepDistance = bullet
          ? Math.hypot(bullet.velocity[0], bullet.velocity[1]) * DT
          : Number.NaN;
        const wallWidth =
          wall && wall.shape.type === "box" ? wall.shape.halfExtents[0] * 2 : Number.NaN;
        rows.push({
          key: "Discrete bullet ↔ wall",
          value: discrete
            ? "contact reported by contacts()"
            : `no contact — ${fmt(stepDistance, 2)} units/step vs ${fmt(wallWidth, 2)}-unit wall`,
          tone: discrete ? "bad" : "hot",
        });
      }
    }

    rows.push({ key: "Tolerance", value: String(world.tolerance) });

    wb.stats.setRows(rows);
  }

  /* ---------------------------------------------------------------------- */
  /* Render                                                                  */
  /* ---------------------------------------------------------------------- */

  function render(): void {
    if (!world) return;
    validateSelection();
    const preset = presetInfo(currentPresetId);
    let bodies: CollisionBody[] = [];
    try {
      bodies = world.toArray();
    } catch (error) {
      wb.log.append(`toArray() failed: ${errorMessage(error)}`, "bad");
    }
    refreshPhaseRows(false);
    try {
      candidatesNow = world.candidatePairs();
    } catch (error) {
      candidatesNow = [];
      wb.log.append(`candidatePairs() failed: ${errorMessage(error)}`, "bad");
    }
    try {
      contactsNow = world.contacts();
    } catch (error) {
      contactsNow = [];
      wb.log.append(`contacts() failed: ${errorMessage(error)}`, "bad");
    }
    const probe =
      selectedA !== null && selectedB !== null ? buildProbe(selectedA, selectedB) : null;

    let bulletHit: ContinuousHit | null = null;
    if (
      preset.bullet &&
      world.has(preset.bullet.bulletId) &&
      world.has(preset.bullet.wallId)
    ) {
      try {
        bulletHit = world.sweepPair(
          preset.bullet.bulletId,
          preset.bullet.wallId,
          preset.bullet.horizon,
        );
      } catch (error) {
        bulletHit = null;
        wb.log.append(`sweepPair(bullet, wall) failed: ${errorMessage(error)}`, "bad");
      }
    }

    drawStage(preset, bodies, probe, bulletHit);
    renderTable(bodies, probe);
    renderStats(preset, bodies, probe, bulletHit);

    const phase = phaseInfo(currentPhase);
    wb.setStageAside(
      `${phase.label} · ${bodies.length} bodies · ${world.candidateCount} candidates · ${
        contactsNow.length
      } contacts · frame ${world.frame}`,
    );
    if (wb.transport) {
      // Open-ended simulation: there is no fixed step total, so setStepCount would
      // display "idle". Reuse the counter slot for the live frame/time instead.
      const stepMeta = wb.transport.element.querySelector<HTMLElement>(".wb-step-count");
      if (stepMeta) {
        stepMeta.textContent =
          world.frame > 0
            ? `frame ${world.frame} · t = ${fmt(world.time, 3)} s`
            : "idle";
      }
      wb.transport.setStatus(
        playing
          ? `Running · frame ${world.frame} · t = ${fmt(world.time, 2)} s · ${fmt(speed, 1)}×`
          : world.frame > 0
            ? `Paused · frame ${world.frame} · t = ${fmt(world.time, 2)} s`
            : "Ready — Step or Play calls solver.step(1/30 s)",
        playing ? "accent" : "muted",
      );
    }
    if (removeButton) removeButton.disabled = selectedA === null;
  }

  /* ---------------------------------------------------------------------- */
  /* Boot                                                                    */
  /* ---------------------------------------------------------------------- */

  loadPreset(PRESETS[0].id, true);
  wb.log.append(
    `ready · broad phases ${PHASES.map((candidate) => candidate.short).join(", ")} · all exact AABB filters (equal candidate sets) · speed changes steps/s, not dt`,
    "muted",
  );
  wb.log.append(
    "click one body then another (or a candidate link / contact) to probe · drag bodies to call setPosition() · Edit panel adds/removes bodies",
    "muted",
  );

  return {
    dispose() {
      ticker?.stop();
      wb.dispose();
    },
  };
}

export const collisionApp: AppDefinition = {
  id: "collision",
  code: "A8",
  name: "Collision Detection",
  tagline: "Broad-phase filters, narrow-phase tests, confirmed contacts.",
  summary: SUMMARY,
  useCases: USE_CASES,
  solver: "CollisionWorld",
  mount(host) {
    return mountCollision(host);
  },
};
