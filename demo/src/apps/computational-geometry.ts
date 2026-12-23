/**
 * A9 — Computational Geometry workbench.
 *
 * Drives the real `ComputationalGeometrySolver` through its public API only: points and named
 * polygon regions (`addPoint`, `addPolygon`, `removePoint`, `getPolygon`, ...), cached structures
 * (`hull`, `delaunay`, `voronoi`, `closestPair`, `diameter`, `width`,
 * `minimumAreaBoundingRectangle`), proximity queries (`nearest`, `within`), point location
 * (`locate`) and polygon booleans (`boolean`). Every geometric answer shown on the stage is
 * computed by the library. The UI projects coordinates to the SVG stage, clips Voronoi cells to the
 * view box, and replays a presentation walk over the one-shot results — the library exposes no
 * incremental hull/triangulation step API, and the stage note says so.
 */
import {
  ComputationalGeometrySolver,
  polygonArea,
  polygonPerimeter,
} from "@ds/applications/computational-geometry/index.ts";
import type {
  ClosestPairResult,
  DelaunayTriangulation,
  DiameterResult,
  GeometryNearest,
  GeometryPoint,
  MinimumAreaRectangle,
  Point2D,
  PointLocationResult,
  PolygonBooleanOperation,
  Polygon2D,
  VoronoiDiagram,
} from "@ds/applications/computational-geometry/index.ts";
import { haloText } from "../viz/svg.ts";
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
  svgEl,
  theme,
} from "./kit.ts";
import type {
  InspectorKeyValue,
  InspectorTableRow,
  StageHandle,
  StageWorld,
  Ticker,
  Tone,
} from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Metadata and world                                                          */
/* -------------------------------------------------------------------------- */

const APP_TAGLINE = "Edit geometry, compute exact structures, probe what comes back.";
const APP_SUMMARY =
  "A computational geometry workbench for editing a point set and polygon regions, then inspecting the exact structures the library computes: convex hull, Delaunay triangulation, Voronoi diagram, closest pair, rotating-calipers measures, minimum-area rectangle, point location and polygon booleans. All geometric answers come from ComputationalGeometrySolver; the transport replays a presentation walk over its one-shot results.";
const APP_USE_CASES =
  "Geometric algorithms turn a set of points or segments into structures such as convex hulls, Delaunay triangulations and nearest-neighbor graphs. These structures drive mesh generation, geographic analysis, collision queries and shape reconstruction, yet degenerate inputs — collinear points, shared endpoints, cocircular sites — often expose brittle implementations. This workbench lets you construct a point set, run the solver and inspect the resulting cells, edges and orientation tests. Use it to see which points become hull vertices, how a triangulation connects neighbors, and why a small coordinate change can alter the structure. The same primitives recur across CAD, mapping, computer vision and scientific computing.";

const STAGE_WIDTH = 802;
const STAGE_HEIGHT = 570;
const STAGE_PADDING = 24;
const WORLD: StageWorld = { x: -13, y: -9, width: 26, height: 18 };
const BASE_TICK_MS = 620;
const DEFAULT_RADIUS = 2.5;
const MAX_RADIUS = 12;
const VORONOI_COLOR = "#8f9dff";
const PRESENTATION_NOTE =
  "Transport replays a presentation walk over the list of one-shot solver results; this library exposes no incremental hull or triangulation step API. Every output is computed by ComputationalGeometrySolver. The minimum-width strip is drawn by the UI by testing hull edges, while its reported value comes from solver.width().";

const EMPTY_RECTANGLE: MinimumAreaRectangle = {
  area: 0,
  width: 0,
  height: 0,
  angle: 0,
  corners: [
    [0, 0],
    [0, 0],
    [0, 0],
    [0, 0],
  ],
};

/* -------------------------------------------------------------------------- */
/* Types                                                                       */
/* -------------------------------------------------------------------------- */

type OverlayKey =
  | "hull"
  | "delaunay"
  | "voronoi"
  | "circum"
  | "closest"
  | "diameter"
  | "width"
  | "rectangle";

type Overlays = Record<OverlayKey, boolean>;
type BoolChoice = "off" | PolygonBooleanOperation;
type WalkKey = Exclude<OverlayKey, "circum"> | "boolean";

const OVERLAY_KEYS: readonly OverlayKey[] = [
  "hull",
  "delaunay",
  "voronoi",
  "circum",
  "closest",
  "diameter",
  "width",
  "rectangle",
];

const BOOLEAN_OPTIONS: readonly { label: string; value: BoolChoice }[] = [
  { label: "Off", value: "off" },
  { label: "Union (a ∪ b)", value: "union" },
  { label: "Intersection (a ∩ b)", value: "intersection" },
  { label: "Difference (a − b)", value: "difference" },
  { label: "XOR (symmetric difference)", value: "xor" },
];

function booleanLabel(choice: BoolChoice): string {
  return BOOLEAN_OPTIONS.find((option) => option.value === choice)?.label ?? choice;
}

function makeOverlays(overrides: Partial<Overlays> = {}): Overlays {
  return {
    hull: false,
    delaunay: false,
    voronoi: false,
    circum: false,
    closest: false,
    diameter: false,
    width: false,
    rectangle: false,
    ...overrides,
  };
}

interface PresetRegion {
  readonly id: string;
  readonly ring: readonly Point2D[];
}

interface GeometryPreset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly points: readonly Point2D[];
  readonly polygons: readonly PresetRegion[];
  readonly booleanOp: BoolChoice;
  readonly overlays: Overlays;
}

interface WalkItem {
  readonly key: WalkKey;
  readonly label: string;
}

interface WalkState {
  step: number;
  readonly items: WalkItem[];
}

interface DragInfo {
  readonly kind: "point" | "polygon";
  readonly id: string;
  readonly vertex: number;
  readonly original: Point2D;
  readonly clientX: number;
  readonly clientY: number;
  moved: boolean;
  current: Point2D;
}

interface GeometryComputation {
  readonly errors: string[];
  readonly points: GeometryPoint[];
  readonly hull: Point2D[];
  readonly hullArea: number;
  readonly hullPerimeter: number;
  readonly hullIds: Set<string>;
  readonly delaunay: DelaunayTriangulation | null;
  readonly voronoi: VoronoiDiagram | null;
  readonly closest: ClosestPairResult | null;
  readonly closestIds: { a: string; b: string } | null;
  readonly diameter: DiameterResult | null;
  readonly diameterIds: { a: string; b: string } | null;
  readonly width: number;
  readonly rectangle: MinimumAreaRectangle;
  readonly rectangleDegenerate: boolean;
  readonly polygonA: Polygon2D | null;
  readonly polygonB: Polygon2D | null;
  readonly booleanResult: Polygon2D[] | null;
  readonly booleanArea: number;
  readonly selected: GeometryPoint | null;
  readonly nearestOther: GeometryNearest | null;
  readonly withinList: GeometryNearest[];
  readonly location: PointLocationResult | null;
  readonly siteIds: string[];
  readonly walkItems: WalkItem[];
}

interface DemoState {
  solver: ComputationalGeometrySolver;
  presetId: string;
  overlay: Overlays;
  booleanOp: BoolChoice;
  selectedId: string | null;
  radius: number;
  message: string;
  messageTone: Tone;
  walk: WalkState | null;
}

/* -------------------------------------------------------------------------- */
/* Pure helpers                                                                */
/* -------------------------------------------------------------------------- */

function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "—";
  const rounded = Math.round(value * 10 ** digits) / 10 ** digits;
  return Object.is(rounded, -0) ? "0" : String(rounded);
}

function fmtPoint(point: Point2D): string {
  return `(${fmt(point[0])}, ${fmt(point[1])})`;
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

function coordinateKey(point: Point2D): string {
  return `${point[0]},${point[1]}`;
}

function findPointId(points: readonly GeometryPoint[], target: Point2D): string | null {
  const key = coordinateKey(target);
  for (const entry of points) {
    if (coordinateKey(entry.point) === key) return entry.id;
  }
  return null;
}

function uniqueSiteIds(points: readonly GeometryPoint[]): string[] {
  const seen = new Set<string>();
  const ids: string[] = [];
  for (const entry of points) {
    const key = coordinateKey(entry.point);
    if (seen.has(key)) continue;
    seen.add(key);
    ids.push(entry.id);
  }
  return ids;
}

/** Drop the repeated closing vertex so handles and edits work on an open ring. */
function openRing(ring: readonly Point2D[]): Point2D[] {
  if (ring.length > 1) {
    const first = ring[0];
    const last = ring[ring.length - 1];
    if (first[0] === last[0] && first[1] === last[1]) return ring.slice(0, -1);
  }
  return ring.slice();
}

/** Sutherland–Hodgman clip of a ring against the world rectangle. */
function clipRingToRect(ring: readonly Point2D[], world: StageWorld): Point2D[] {
  if (ring.length < 3) return [];
  let input: Point2D[] = ring.slice();
  const first = input[0];
  const last = input[input.length - 1];
  if (first && last && first[0] === last[0] && first[1] === last[1]) input = input.slice(0, -1);

  const planes: Array<{
    inside: (point: Point2D) => boolean;
    intersect: (a: Point2D, b: Point2D) => Point2D;
  }> = [
    {
      inside: (point) => point[0] >= world.x,
      intersect: (a, b) => {
        const t = Math.abs(b[0] - a[0]) < 1e-12 ? 0 : (world.x - a[0]) / (b[0] - a[0]);
        return [world.x, a[1] + t * (b[1] - a[1])];
      },
    },
    {
      inside: (point) => point[0] <= world.x + world.width,
      intersect: (a, b) => {
        const edge = world.x + world.width;
        const t = Math.abs(b[0] - a[0]) < 1e-12 ? 0 : (edge - a[0]) / (b[0] - a[0]);
        return [edge, a[1] + t * (b[1] - a[1])];
      },
    },
    {
      inside: (point) => point[1] >= world.y,
      intersect: (a, b) => {
        const t = Math.abs(b[1] - a[1]) < 1e-12 ? 0 : (world.y - a[1]) / (b[1] - a[1]);
        return [a[0] + t * (b[0] - a[0]), world.y];
      },
    },
    {
      inside: (point) => point[1] <= world.y + world.height,
      intersect: (a, b) => {
        const edge = world.y + world.height;
        const t = Math.abs(b[1] - a[1]) < 1e-12 ? 0 : (edge - a[1]) / (b[1] - a[1]);
        return [a[0] + t * (b[0] - a[0]), edge];
      },
    },
  ];

  for (const plane of planes) {
    if (input.length === 0) break;
    const output: Point2D[] = [];
    for (let index = 0; index < input.length; index += 1) {
      const current = input[index];
      const previous = input[(index + input.length - 1) % input.length];
      const currentInside = plane.inside(current);
      const previousInside = plane.inside(previous);
      if (currentInside) {
        if (!previousInside) output.push(plane.intersect(previous, current));
        output.push(current);
      } else if (previousInside) {
        output.push(plane.intersect(previous, current));
      }
    }
    input = output;
  }
  return input;
}

interface WidthSupport {
  readonly width: number;
  readonly a: Point2D;
  readonly b: Point2D;
  readonly far: Point2D;
  readonly offset: Point2D;
}

/**
 * Pick the hull edge and opposite vertex that realise the minimum width. This only chooses the
 * picture to draw for the solver's `width()` scalar; the value shown comes from the solver.
 */
function minimumWidthSupport(hull: readonly Point2D[]): WidthSupport | null {
  if (hull.length < 3) return null;
  let best: WidthSupport | null = null;
  for (let index = 0; index < hull.length; index += 1) {
    const a = hull[index];
    const b = hull[(index + 1) % hull.length];
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const length = Math.hypot(ex, ey);
    if (length < 1e-12) continue;
    let far: Point2D = a;
    let farDistance = -1;
    for (const candidate of hull) {
      const distance = Math.abs(ex * (candidate[1] - a[1]) - ey * (candidate[0] - a[0])) / length;
      if (distance > farDistance) {
        farDistance = distance;
        far = candidate;
      }
    }
    if (best === null || farDistance < best.width) {
      const ux = ex / length;
      const uy = ey / length;
      const projection = (far[0] - a[0]) * ux + (far[1] - a[1]) * uy;
      const offset: Point2D = [far[0] - (a[0] + ux * projection), far[1] - (a[1] + uy * projection)];
      best = { width: farDistance, a, b, far, offset };
    }
  }
  return best;
}

/* -------------------------------------------------------------------------- */
/* Preset data                                                                 */
/* -------------------------------------------------------------------------- */

function randomCloud(count: number, seed: number): Point2D[] {
  let state = seed >>> 0;
  const next = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  const points: Point2D[] = [];
  const seen = new Set<string>();
  while (points.length < count) {
    const x = Math.round((-11 + next() * 22) * 100) / 100;
    const y = Math.round((-7.2 + next() * 14.4) * 100) / 100;
    const key = `${x},${y}`;
    if (seen.has(key)) continue;
    seen.add(key);
    points.push([x, y]);
  }
  return points;
}

function gridWithOutliers(): Point2D[] {
  const points: Point2D[] = [];
  for (const x of [-8, -4, 0, 4, 8]) {
    for (const y of [-6, -2, 2, 6]) points.push([x, y]);
  }
  points.push([-11.4, -7.8], [11.6, 7.9], [10.8, -8.2], [-10.2, 8.3], [11.9, 0.4]);
  return points;
}

function collinearCloud(): Point2D[] {
  const points: Point2D[] = [];
  for (let index = 0; index <= 14; index += 1) {
    const x = Number((-9 + index * (18 / 14)).toFixed(2));
    points.push([x, 0]);
  }
  points.push([-9, -6], [9, -6], [-5.5, 6], [0, 7], [5.5, 6]);
  // Deliberate duplicate coordinates: closestPair reports distance 0 and Delaunay collapses
  // duplicate sites while Voronoi still gets one cell per unique site.
  points.push([0, 0], [-5.14, 0], [9, 0]);
  return points;
}

const PRESETS: readonly GeometryPreset[] = [
  {
    id: "random-cloud",
    label: "Random cloud · 30 points",
    description:
      "Thirty deterministic pseudo-random points. Hull, Delaunay, Voronoi and all rotator measures run on the same point set.",
    points: randomCloud(30, 0x51ed270b),
    polygons: [],
    booleanOp: "off",
    overlays: makeOverlays({ hull: true, closest: true }),
  },
  {
    id: "grid-outliers",
    label: "Grid + outliers",
    description:
      "A 5×5 grid with five far outliers. The outliers dominate the hull, while the minimum-area rectangle stays flush with a hull edge.",
    points: gridWithOutliers(),
    polygons: [],
    booleanOp: "off",
    overlays: makeOverlays({ hull: true, rectangle: true, diameter: true }),
  },
  {
    id: "collinear-heavy",
    label: "Collinear-heavy (duplicates)",
    description:
      "Fifteen collinear points, a few off-line points, and three deliberate duplicates. Duplicates make the closest pair distance 0; Delaunay collapses duplicate sites; collinear sites build strip-shaped Voronoi cells.",
    points: collinearCloud(),
    polygons: [],
    booleanOp: "off",
    overlays: makeOverlays({ hull: true, closest: true, delaunay: true }),
  },
  {
    id: "overlap-polygons",
    label: "Two overlapping polygons",
    description:
      "Two named regions, a (blue) and b (amber), overlap. Choose union, intersection, difference or XOR; drag any square handle to edit a polygon vertex. Points are included for hull, proximity and location queries.",
    points: [
      [-11, 7],
      [-7, -7],
      [0, 0],
      [2, -3],
      [8, -8],
      [11, 6],
      [6, 2],
      [-3, 2],
      [9, 8],
    ],
    polygons: [
      {
        id: "a",
        ring: [
          [-9, -4],
          [0, -6],
          [5, -2],
          [3, 4],
          [-5, 5],
          [-8, 1],
        ],
      },
      {
        id: "b",
        ring: [
          [-2, -7],
          [7, -5],
          [10, 1],
          [6, 7],
          [-1, 5],
          [-4, 0],
        ],
      },
    ],
    booleanOp: "union",
    overlays: makeOverlays({ hull: true, closest: true }),
  },
  {
    id: "nested-regions",
    label: "Nested regions",
    description:
      "Region b is strictly inside region a. Difference produces a donut with a hole, intersection gives b, union gives a, and XOR keeps the frame plus the island. Click points inside, between or outside the regions to query locate().",
    points: [
      [0, 0],
      [1.5, -1],
      [-2, 1.5],
      [5, 4],
      [-7, 5],
      [10, 8],
      [-11, -8],
      [0, 7.5],
      [7, -5.5],
    ],
    polygons: [
      {
        id: "a",
        ring: [
          [-9, -6.5],
          [9, -6.5],
          [9, 6.5],
          [-9, 6.5],
        ],
      },
      {
        id: "b",
        ring: [
          [-3, -2.5],
          [3, -2.5],
          [3, 2.5],
          [-3, 2.5],
        ],
      },
    ],
    booleanOp: "difference",
    overlays: makeOverlays({ closest: true }),
  },
];

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountComputationalGeometry(host: HTMLElement): AppInstance {
  const state: DemoState = {
    solver: new ComputationalGeometrySolver({ seed: 7 }),
    presetId: PRESETS[0].id,
    overlay: makeOverlays(PRESETS[0].overlays),
    booleanOp: PRESETS[0].booleanOp,
    selectedId: null,
    radius: DEFAULT_RADIUS,
    message: "",
    messageTone: "muted",
    walk: null,
  };

  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let fillsLayer: SVGGElement;
  let linesLayer: SVGGElement;
  let pointsLayer: SVGGElement;
  let handlesLayer: SVGGElement;
  let labelsLayer: SVGGElement;
  let messageEl: HTMLElement;
  let booleanSelect: HTMLSelectElement;
  let presetSelect: HTMLSelectElement;
  const toggleInputs: Partial<Record<OverlayKey, HTMLInputElement>> = {};
  let drag: DragInfo | null = null;
  let dragPos: Point2D | null = null;
  let suppressClick = false;
  let lastErrorSignature = "";

  const wb = createWorkbench(host, {
    code: "A9",
    name: "Computational Geometry",
    tagline: APP_TAGLINE,
    summary: APP_SUMMARY,
    useCases: APP_USE_CASES,
    solver: "ComputationalGeometrySolver",
    stageTitle: "Geometry stage",
    stageAside: "",
    stageNote: PRESENTATION_NOTE,
    statsTitle: "Solver state",
    inspectorTitle: "Points & query",
    inspectorAside: "click a point to query",
    logTitle: "Geometry log",
    logCap: 160,
    transport: {
      label: "Result walk",
      initialSpeed: 2,
      onPlay: () => playWalk(),
      onPause: () => pauseWalk(),
      onStep: () => stepWalk(),
      onReset: () => resetWalk(),
      onSpeed: (speed) => setSpeed(speed),
    },
  });

  ticker = createTicker(onTick, BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* ------------------------------- toolbars ------------------------------- */

  const controls = createToolbar({ ariaLabel: "Preset and point controls" });
  wb.tools.append(controls.element);
  presetSelect = controls.select(
    "Preset",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    PRESETS[0].id,
    (value) => loadPreset(value),
  );
  controls.button("Delete selected", () => deleteSelected(), {
    title: "Delete the selected point (Delete or Backspace)",
  });
  controls.button("Clear points", () => clearPoints(), {
    title: "Remove every point; polygon regions stay",
  });

  const overlayBar = createToolbar({ ariaLabel: "Overlay toggles" });
  wb.tools.append(overlayBar.element);
  const toggleGroup = overlayBar.group("wb-toggle-group");
  addToggle(toggleGroup, "hull", "Convex hull", "solver.hull()");
  addToggle(toggleGroup, "delaunay", "Delaunay", "solver.delaunay()");
  addToggle(toggleGroup, "voronoi", "Voronoi", "solver.voronoi()");
  addToggle(toggleGroup, "circum", "Circumcenters", "Delaunay triangle circumcentres");
  addToggle(toggleGroup, "closest", "Closest pair", "solver.closestPair()");
  addToggle(toggleGroup, "diameter", "Diameter", "solver.diameter() (rotating calipers)");
  addToggle(toggleGroup, "width", "Min width", "solver.width() with a UI-selected support strip");
  addToggle(toggleGroup, "rectangle", "Min-area rect", "solver.minimumAreaBoundingRectangle()");

  const queryBar = createToolbar({ ariaLabel: "Query and boolean controls" });
  wb.tools.append(queryBar.element);
  queryBar.range("Query radius", {
    min: 0,
    max: MAX_RADIUS,
    step: 0.25,
    value: DEFAULT_RADIUS,
    onInput: (value) => {
      state.radius = value;
      render();
    },
    format: (value) => value.toFixed(2),
  });
  booleanSelect = queryBar.select(
    "Boolean (regions a, b)",
    BOOLEAN_OPTIONS,
    state.booleanOp,
    (value) => setBooleanOp(value as BoolChoice),
  );

  wb.tools.append(
    htmlEl("p", {
      className: "wb-hint",
      text: "Click empty space to add a point · click a point to select it · drag a point or a square polygon handle to move it · Delete removes the selection · the radius slider drives the within() query and the locate() result is shown for the selected point.",
    }),
  );
  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(messageEl);

  /* --------------------------------- stage -------------------------------- */

  stage = createStage(wb.stageHost, {
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    padding: STAGE_PADDING,
    world: WORLD,
    grid: { step: 2 },
    minWidth: 620,
    ariaLabel:
      "Point cloud stage with convex hull, Delaunay triangulation, Voronoi cells, proximity queries and polygon boolean overlays",
  });
  wb.addCleanup(() => stage.dispose());

  const axesLayer = stage.layer("axes");
  fillsLayer = stage.layer("fills");
  linesLayer = stage.layer("lines");
  pointsLayer = stage.layer("points");
  handlesLayer = stage.layer("handles");
  labelsLayer = stage.layer("labels");

  legend(wb.legendHost, [
    { label: "Point", color: theme.accent, shape: "dot" },
    { label: "Convex hull", color: theme.accent, shape: "line" },
    { label: "Delaunay / Voronoi", color: VORONOI_COLOR, shape: "line" },
    { label: "Closest pair / rect", color: theme.hot, shape: "line" },
    { label: "Diameter / width", color: theme.good, shape: "line" },
    { label: "Boolean result", color: theme.good, shape: "square" },
    { label: "Query radius", color: theme.good, shape: "dashed" },
  ]);

  // Axes are static: the world mapping never changes in this workbench.
  {
    const origin = stage.toPx(0, 0);
    const left = stage.toPx(WORLD.x, 0);
    const right = stage.toPx(WORLD.x + WORLD.width, 0);
    const top = stage.toPx(0, WORLD.y);
    const bottom = stage.toPx(0, WORLD.y + WORLD.height);
    axesLayer.append(
      svgEl("line", {
        x1: left.x,
        y1: origin.y,
        x2: right.x,
        y2: origin.y,
        stroke: theme.line,
        "stroke-width": 1.2,
      }),
      svgEl("line", {
        x1: origin.x,
        y1: top.y,
        x2: origin.x,
        y2: bottom.y,
        stroke: theme.line,
        "stroke-width": 1.2,
      }),
      haloText(right.x - 5, origin.y - 10, "x", {
        size: 10,
        fill: theme.faint,
        mono: true,
        weight: 600,
        anchor: "end",
      }),
      haloText(origin.x + 9, top.y + 8, "y", {
        size: 10,
        fill: theme.faint,
        mono: true,
        weight: 600,
        anchor: "start",
      }),
    );
  }

  /* --------------------------- event listeners ---------------------------- */

  stage.svg.addEventListener("pointerdown", onStagePointerDown);
  stage.svg.addEventListener("click", onStageClick);
  window.addEventListener("pointermove", onWindowPointerMove);
  window.addEventListener("pointerup", onWindowPointerUp);
  window.addEventListener("pointercancel", onWindowPointerCancel);
  window.addEventListener("keydown", onWindowKeyDown);
  wb.addCleanup(() => {
    stage.svg.removeEventListener("pointerdown", onStagePointerDown);
    stage.svg.removeEventListener("click", onStageClick);
    window.removeEventListener("pointermove", onWindowPointerMove);
    window.removeEventListener("pointerup", onWindowPointerUp);
    window.removeEventListener("pointercancel", onWindowPointerCancel);
    window.removeEventListener("keydown", onWindowKeyDown);
  });

  /* ------------------------------ initial load ---------------------------- */

  loadPreset(PRESETS[0].id);
  wb.log.append(
    "click empty space to add a point · click a point to select · drag points or polygon handles",
    "muted",
  );
  wb.log.append(
    "transport: result walk replays one-shot solver results; it is not an incremental algorithm",
    "muted",
  );

  /* ======================================================================== */
  /* Helpers: solver state                                                    */
  /* ======================================================================== */

  function applyPresetToSolver(preset: GeometryPreset): string | null {
    const solver = new ComputationalGeometrySolver({ seed: 7 });
    try {
      preset.points.forEach((point, index) => {
        solver.addPoint(point, `p${index + 1}`);
      });
      for (const region of preset.polygons) solver.addPolygon(region.id, region.ring);
    } catch (error) {
      return errorMessage(error);
    }
    state.solver = solver;
    return null;
  }

  function loadPreset(presetId: string): void {
    const preset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    stopPlayback();
    const failure = applyPresetToSolver(preset);
    if (failure !== null) {
      setMessage(`Could not load preset — ${failure}`, "bad");
      wb.log.append(`preset “${preset.label}” failed: ${failure}`, "bad");
      presetSelect.value = state.presetId;
      render();
      return;
    }
    state.presetId = preset.id;
    state.overlay = makeOverlays(preset.overlays);
    state.booleanOp = preset.booleanOp;
    state.selectedId = null;
    state.walk = null;
    state.message = "";
    for (const key of OVERLAY_KEYS) {
      const input = toggleInputs[key];
      if (input) input.checked = state.overlay[key];
    }
    booleanSelect.value = state.booleanOp;
    presetSelect.value = preset.id;
    wb.setStageNote(`${preset.description} ${PRESENTATION_NOTE}`);
    wb.log.append(
      `loaded preset “${preset.label}” · ${preset.points.length} points${
        preset.polygons.length > 0 ? ` · ${preset.polygons.length} polygons (a, b)` : ""
      }`,
      "accent",
    );
    render();
  }

  function setBooleanOp(value: BoolChoice): void {
    state.booleanOp = value;
    cancelWalk();
    state.message =
      value === "off" ? "Boolean overlay off" : `Boolean operation → ${booleanLabel(value)}`;
    state.messageTone = "accent";
    wb.log.append(
      `boolean op → ${value}${value === "off" ? "" : " on stored regions a, b"}`,
      "accent",
    );
    render();
  }

  function addToggle(
    group: HTMLElement,
    key: OverlayKey,
    label: string,
    title: string,
  ): void {
    const input = htmlEl("input", {
      attrs: { type: "checkbox", "aria-label": label, title },
    });
    input.checked = state.overlay[key];
    input.style.accentColor = theme.accent;
    input.style.margin = "0";
    input.addEventListener("change", () => {
      state.overlay[key] = input.checked;
      state.message = "";
      wb.log.append(`overlay ${label} ${input.checked ? "on" : "off"}`, "muted");
      render();
    });
    const wrapper = htmlEl("label", { attrs: { title } });
    wrapper.style.cssText =
      "display:flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);cursor:pointer;white-space:nowrap;";
    wrapper.append(input, htmlEl("span", { text: label }));
    group.append(wrapper);
    toggleInputs[key] = input;
  }

  function nextPointId(): string {
    let index = 1;
    while (state.solver.hasPoint(`p${index}`)) index += 1;
    return `p${index}`;
  }

  /* ======================================================================== */
  /* Computation                                                              */
  /* ======================================================================== */

  function computeGeometry(): GeometryComputation {
    const errors: string[] = [];
    const attempt = <T,>(label: string, fallback: T, run: () => T): T => {
      try {
        return run();
      } catch (error) {
        errors.push(`${label}: ${errorMessage(error)}`);
        return fallback;
      }
    };

    const solver = state.solver;
    const points = solver.toArray();
    const polygonA = solver.hasPolygon("a") ? solver.getPolygon("a") ?? null : null;
    const polygonB = solver.hasPolygon("b") ? solver.getPolygon("b") ?? null : null;

    const hull = attempt<Point2D[]>("hull", [], () => solver.hull());
    const hullArea =
      hull.length >= 3 ? attempt("hull area", 0, () => polygonArea(hull)) : 0;
    let hullPerimeter = 0;
    if (hull.length >= 3) {
      hullPerimeter = attempt("hull perimeter", 0, () => polygonPerimeter(hull));
    } else if (hull.length === 2) {
      hullPerimeter = 2 * Math.hypot(hull[1][0] - hull[0][0], hull[1][1] - hull[0][1]);
    }

    const delaunay = attempt<DelaunayTriangulation | null>("delaunay", null, () =>
      solver.delaunay(),
    );
    const voronoi = attempt<VoronoiDiagram | null>("voronoi", null, () => solver.voronoi());
    const closest =
      attempt<ClosestPairResult | undefined>("closest pair", undefined, () =>
        solver.closestPair(),
      ) ?? null;
    const diameter =
      points.length >= 2
        ? attempt<DiameterResult | null>("diameter", null, () => solver.diameter())
        : null;
    const width =
      points.length >= 3 ? attempt("width", 0, () => solver.width()) : 0;
    const rectangle = attempt<MinimumAreaRectangle>(
      "min-area rectangle",
      EMPTY_RECTANGLE,
      () => solver.minimumAreaBoundingRectangle(),
    );
    // A real non-collinear hull has positive minimum width, so a zero-area rectangle is a
    // degenerate rotator result. Surface it instead of silently drawing an invisible overlay.
    const rectangleDegenerate =
      hull.length >= 3 && width > 1e-9 && rectangle.area <= 1e-9;
    if (rectangleDegenerate) {
      errors.push(
        `min-area rectangle returned a degenerate rectangle (area ${fmt(
          rectangle.area,
        )}, height ${fmt(rectangle.height)}) while width() = ${fmt(width)}`,
      );
    }

    const hullIds = new Set<string>();
    for (const point of hull) {
      const id = findPointId(points, point);
      if (id !== null) hullIds.add(id);
    }

    let closestIds: { a: string; b: string } | null = null;
    if (closest !== null) {
      closestIds = {
        a: points[closest.indexA]?.id ?? findPointId(points, closest.a) ?? "?",
        b: points[closest.indexB]?.id ?? findPointId(points, closest.b) ?? "?",
      };
    }
    let diameterIds: { a: string; b: string } | null = null;
    if (diameter !== null) {
      diameterIds = {
        a: findPointId(points, diameter.a) ?? "?",
        b: findPointId(points, diameter.b) ?? "?",
      };
    }

    const op = state.booleanOp;
    let booleanResult: Polygon2D[] | null = null;
    if (op !== "off" && polygonA !== null && polygonB !== null) {
      booleanResult = attempt<Polygon2D[]>(
        `boolean ${op}`,
        [],
        () => solver.boolean(op, "a", "b"),
      );
    }
    const booleanArea =
      booleanResult !== null ? attempt("boolean area", 0, () => polygonArea(booleanResult)) : 0;

    const selected =
      state.selectedId !== null ? solver.getPoint(state.selectedId) ?? null : null;
    let nearestOther: GeometryNearest | null = null;
    let withinList: GeometryNearest[] = [];
    let location: PointLocationResult | null = null;
    if (selected !== null) {
      if (points.length > 1) {
        const nearest = attempt<GeometryNearest[]>("nearest", [], () =>
          solver.nearest(selected.point, Math.min(points.length, 4)),
        );
        nearestOther = nearest.find((entry) => entry.id !== selected.id) ?? null;
      }
      const radius = state.radius;
      withinList = attempt<GeometryNearest[]>("within", [], () =>
        solver.within(selected.point, radius),
      ).filter((entry) => entry.id !== selected.id);
      if (polygonA !== null || polygonB !== null) {
        location = attempt<PointLocationResult>(
          "locate",
          { regions: [], indices: [] },
          () => solver.locate(selected.point),
        );
      }
    }

    const siteIds = uniqueSiteIds(points);

    const walkItems: WalkItem[] = [];
    if (hull.length > 0) {
      walkItems.push({ key: "hull", label: `convex hull (${hull.length} vertices)` });
    }
    if (delaunay !== null && delaunay.triangleCount > 0) {
      walkItems.push({
        key: "delaunay",
        label: `Delaunay triangulation (${delaunay.triangleCount} triangles)`,
      });
    }
    if (voronoi !== null && voronoi.cells.length > 0) {
      walkItems.push({ key: "voronoi", label: `Voronoi diagram (${voronoi.cells.length} cells)` });
    }
    if (closest !== null) {
      walkItems.push({ key: "closest", label: `closest pair (distance ${fmt(closest.distance)})` });
    }
    if (diameter !== null) {
      walkItems.push({ key: "diameter", label: `diameter (${fmt(diameter.distance)})` });
    }
    if (points.length >= 3) {
      walkItems.push({ key: "width", label: `minimum width (${fmt(width)})` });
      walkItems.push({
        key: "rectangle",
        label: `minimum-area rectangle (area ${fmt(rectangle.area)})`,
      });
    }
    if (booleanResult !== null) {
      walkItems.push({
        key: "boolean",
        label: `${booleanLabel(op)} → ${booleanResult.length} polygon${
          booleanResult.length === 1 ? "" : "s"
        }, area ${fmt(booleanArea)}`,
      });
    }

    return {
      errors,
      points,
      hull,
      hullArea,
      hullPerimeter,
      hullIds,
      delaunay,
      voronoi,
      closest,
      closestIds,
      diameter,
      diameterIds,
      width,
      rectangle,
      rectangleDegenerate,
      polygonA,
      polygonB,
      booleanResult,
      booleanArea,
      selected,
      nearestOther,
      withinList,
      location,
      siteIds,
      walkItems,
    };
  }

  /* ======================================================================== */
  /* Rendering                                                                */
  /* ======================================================================== */

  function render(): void {
    if (state.selectedId !== null && !state.solver.hasPoint(state.selectedId)) {
      state.selectedId = null;
    }
    const g = computeGeometry();
    const walk = state.walk;
    const activeWalk = walk !== null ? walk : null;
    const revealed = new Set<WalkKey>();
    if (activeWalk !== null) {
      for (const item of activeWalk.items.slice(0, activeWalk.step)) revealed.add(item.key);
    }
    const shows = (key: WalkKey): boolean => {
      if (key === "boolean") return state.booleanOp !== "off" || revealed.has(key);
      return state.overlay[key] || revealed.has(key);
    };

    /* Messages and errors */
    const signature = g.errors.join("|");
    if (signature.length > 0 && signature !== lastErrorSignature) {
      for (const error of g.errors) wb.log.append(`solver issue — ${error}`, "bad");
    }
    lastErrorSignature = signature;
    const displayedError =
      g.errors.length > 0
        ? `Solver issue — ${g.errors[0]}${g.errors.length > 1 ? ` (+${g.errors.length - 1} more)` : ""}`
        : state.message;
    messageEl.textContent = displayedError;
    messageEl.hidden = displayedError.length === 0;
    messageEl.className =
      g.errors.length > 0
        ? "wb-msg wb-tone-bad"
        : state.message.length > 0
          ? `wb-msg wb-tone-${state.messageTone}`
          : "wb-msg";

    const polygonCount = state.solver.polygonCount;
    wb.setStageAside(
      `${g.points.length} points · ${polygonCount} polygon${polygonCount === 1 ? "" : "s"}${
        activeWalk !== null ? ` · walk ${activeWalk.step}/${activeWalk.items.length}` : ""
      }`,
    );
    wb.stats.setAside(`${g.points.length} points`);
    wb.inspector.setAside(state.selectedId !== null ? `selected ${state.selectedId}` : "click a point to query");

    /* Stats */
    const booleanText =
      g.booleanResult !== null
        ? `${booleanLabel(state.booleanOp)} · ${g.booleanResult.length} polygon${
            g.booleanResult.length === 1 ? "" : "s"
          } · area ${fmt(g.booleanArea)}`
        : state.booleanOp === "off"
          ? "off"
          : g.polygonA === null || g.polygonB === null
            ? "no regions a and b"
            : "—";
    const statsRows: InspectorKeyValue[] = [
      {
        key: "Points",
        value: String(g.points.length),
        tone: g.points.length > 0 ? "accent" : "muted",
      },
      {
        key: "Polygons",
        value:
          polygonCount > 0
            ? `${polygonCount} (${state.solver.polygonIds().join(", ")})`
            : "none",
        tone: polygonCount > 0 ? "accent" : "muted",
      },
      {
        key: "Hull vertices",
        value: String(g.hull.length),
        tone: g.hull.length > 0 ? "accent" : "muted",
      },
      {
        key: "Delaunay triangles",
        value:
          g.delaunay !== null
            ? `${g.delaunay.triangleCount} · ${g.delaunay.edgeCount} edges`
            : "—",
        tone: g.delaunay !== null && g.delaunay.triangleCount > 0 ? "accent" : "muted",
      },
      {
        key: "Voronoi cells",
        value:
          g.voronoi !== null
            ? `${g.voronoi.cells.length} cells · ${g.voronoi.faceCount} faces`
            : "—",
        tone: g.voronoi !== null && g.voronoi.cells.length > 0 ? "accent" : "muted",
      },
      {
        key: "Closest pair",
        value:
          g.closest !== null && g.closestIds !== null
            ? `${g.closestIds.a}–${g.closestIds.b} · ${fmt(g.closest.distance)}`
            : "—",
        tone: g.closest !== null ? "hot" : "muted",
      },
      {
        key: "Diameter",
        value:
          g.diameter !== null
            ? `${fmt(g.diameter.distance)}${
                g.diameterIds !== null ? ` · ${g.diameterIds.a}–${g.diameterIds.b}` : ""
              }`
            : "—",
        tone: g.diameter !== null ? "good" : "muted",
      },
      {
        key: "Minimum width",
        value: g.points.length >= 3 ? fmt(g.width) : "—",
        tone: g.points.length >= 3 ? "good" : "muted",
      },
      {
        key: "Min-area rectangle",
        value:
          g.points.length < 3
            ? "—"
            : g.rectangleDegenerate
              ? `${fmt(g.rectangle.area)} · degenerate solver result`
              : `${fmt(g.rectangle.area)} · ${fmt(g.rectangle.width)} × ${fmt(g.rectangle.height)}`,
        tone: g.points.length >= 3 ? (g.rectangleDegenerate ? "bad" : "hot") : "muted",
      },
      {
        key: "Boolean result",
        value: booleanText,
        tone: g.booleanResult !== null ? "good" : "muted",
      },
    ];
    wb.stats.setRows(statsRows);

    /* Inspector key/value rows */
    const inspectorRows: InspectorKeyValue[] = [
      {
        key: "Selected point",
        value: g.selected !== null ? g.selected.id : "none",
        tone: g.selected !== null ? "accent" : "muted",
      },
      {
        key: "Coordinates",
        value: g.selected !== null ? fmtPoint(g.selected.point) : "—",
        tone: g.selected !== null ? "accent" : "muted",
      },
      {
        key: "Nearest other",
        value:
          g.nearestOther !== null
            ? `${g.nearestOther.id} · distance ${fmt(g.nearestOther.distance)}`
            : "—",
        tone: g.nearestOther !== null ? "good" : "muted",
      },
      {
        key: "Within radius",
        value:
          g.selected !== null
            ? `${g.withinList.length} other point${
                g.withinList.length === 1 ? "" : "s"
              } within ${fmt(state.radius)}`
            : "—",
        tone: g.selected !== null ? "good" : "muted",
      },
      {
        key: "Regions at point",
        value:
          g.selected === null
            ? "—"
            : g.location === null
              ? "no polygon regions stored"
              : g.location.regions.length > 0
                ? g.location.regions.join(", ")
                : "outside all regions",
        tone:
          g.selected !== null && g.location !== null && g.location.regions.length > 0
            ? "good"
            : "muted",
      },
      {
        key: "Hull vertex",
        value:
          g.selected !== null ? (g.hullIds.has(g.selected.id) ? "yes" : "no") : "—",
        tone: g.selected !== null && g.hullIds.has(g.selected.id) ? "accent" : "muted",
      },
    ];
    wb.inspector.setRows(inspectorRows);

    /* Points table */
    const tableRows: InspectorTableRow[] = g.points.map((entry) => {
      const id = entry.id;
      const isSelected = state.selectedId === id;
      const isHull = g.hullIds.has(id);
      const isClosest =
        g.closestIds !== null && (g.closestIds.a === id || g.closestIds.b === id);
      const isDiameter =
        g.diameterIds !== null && (g.diameterIds.a === id || g.diameterIds.b === id);
      const role = htmlEl("span");
      role.style.cssText = "display:inline-flex;flex-wrap:wrap;gap:3px;";
      if (isSelected) role.append(badge("selected", "hot"));
      if (isHull) role.append(badge("hull", "accent"));
      if (isClosest) role.append(badge("closest", "hot"));
      if (isDiameter) role.append(badge("diam", "good"));
      if (!isSelected && !isHull && !isClosest && !isDiameter) {
        role.append(htmlEl("span", { className: "wb-dim", text: "interior" }));
      }
      return {
        id,
        cells: [
          htmlEl("code", { className: "wb-code-inline", text: id }),
          fmt(entry.point[0]),
          fmt(entry.point[1]),
          role,
        ],
        tone: isSelected ? "hot" : isHull ? "accent" : "muted",
        highlight: isSelected,
      };
    });
    wb.inspector.setTable(
      ["Point", "x", "y", "Role"],
      tableRows,
      "No points — click inside the stage to add one.",
    );

    /* Transport */
    const total = activeWalk !== null ? activeWalk.items.length : g.walkItems.length;
    const step = activeWalk !== null ? activeWalk.step : 0;
    wb.transport?.setStepCount(step, total);
    if (activeWalk !== null) {
      if (step >= total) {
        wb.transport?.setStatus(
          "Presentation walk complete — all computed results shown",
          "good",
        );
      } else if (ticker?.isRunning()) {
        wb.transport?.setStatus(
          `Presentation walk ${step}/${total}${
            activeWalk.items[step - 1] ? ` · ${activeWalk.items[step - 1].label}` : ""
          }`,
          "accent",
        );
      } else if (step === 0) {
        wb.transport?.setStatus(
          "Presentation walk ready — press Play or Step (one-shot results, no incremental API)",
          "muted",
        );
      } else {
        wb.transport?.setStatus(`Presentation walk paused at ${step}/${total}`, "accent");
      }
    } else {
      wb.transport?.setStatus(
        total > 0
          ? "Idle — press Play or Step to walk the computed results"
          : "No computed outputs yet — add points or polygon regions",
        "muted",
      );
    }

    /* ------------------------------ drawing ------------------------------ */

    for (const layer of [fillsLayer, linesLayer, pointsLayer, handlesLayer, labelsLayer]) {
      layer.replaceChildren();
    }

    const hud: Array<{ text: string; color: string }> = [];
    if (activeWalk !== null) {
      hud.push({
        text: `Presentation walk ${activeWalk.step}/${activeWalk.items.length} · one-shot results replayed in order`,
        color: theme.hot,
      });
    }

    const pathForRing = (ring: readonly Point2D[], close: boolean): string => {
      let data = "";
      for (let index = 0; index < ring.length; index += 1) {
        const point = ring[index];
        const px = stage.toPx(point[0], point[1]);
        data += `${index === 0 ? "M" : "L"} ${px.x.toFixed(2)} ${px.y.toFixed(2)} `;
      }
      return close ? `${data}Z` : data.trim();
    };
    const pathForPolygon = (polygon: Polygon2D): string =>
      [polygon.outer, ...polygon.holes].map((ring) => pathForRing(ring, true)).join(" ");

    /* Input polygon regions (always drawn, never toggled away) */
    const drawInputPolygon = (polygon: Polygon2D, id: string, color: string): void => {
      const data = pathForPolygon(polygon);
      fillsLayer.append(
        svgEl("path", {
          d: data,
          "fill-rule": "evenodd",
          fill: color,
          opacity: 0.12,
          stroke: "none",
        }),
      );
      linesLayer.append(
        svgEl("path", {
          d: data,
          fill: "none",
          stroke: color,
          "stroke-width": 1.8,
          "stroke-linejoin": "round",
        }),
      );
      const anchorPoint = polygon.outer[0];
      if (anchorPoint) {
        const anchor = stage.toPx(anchorPoint[0], anchorPoint[1]);
        labelsLayer.append(
          haloText(anchor.x + 10, anchor.y - 10, `region ${id}`, {
            size: 11,
            fill: color,
            weight: 700,
            anchor: "start",
          }),
        );
      }
    };
    if (g.polygonA !== null) drawInputPolygon(g.polygonA, "a", theme.accent);
    if (g.polygonB !== null) drawInputPolygon(g.polygonB, "b", theme.hot);
    if (g.polygonA === null && g.polygonB === null) {
      // A boolean operation cannot be evaluated without both regions; the stats panel says so.
    }

    /* Boolean result (solver.boolean) */
    if (g.booleanResult !== null && shows("boolean")) {
      const result = g.booleanResult;
      if (result.length === 0) {
        hud.push({
          text: `${booleanLabel(state.booleanOp)} → empty result (0 polygons)`,
          color: theme.good,
        });
      } else {
        for (const polygon of result) {
          const data = pathForPolygon(polygon);
          fillsLayer.append(
            svgEl("path", {
              d: data,
              "fill-rule": "evenodd",
              fill: theme.good,
              opacity: 0.2,
              stroke: "none",
            }),
          );
          linesLayer.append(
            svgEl("path", {
              d: data,
              fill: "none",
              stroke: theme.good,
              "stroke-width": 2.2,
              "stroke-linejoin": "round",
            }),
          );
        }
        hud.push({
          text: `${booleanLabel(state.booleanOp)} → ${result.length} polygon${
            result.length === 1 ? "" : "s"
          } · total area ${fmt(g.booleanArea)}`,
          color: theme.good,
        });
      }
    }

    /* Voronoi cells (solver.voronoi().cellPolygon, clipped to the view box in the UI) */
    if (g.voronoi !== null && shows("voronoi")) {
      const voronoi = g.voronoi;
      let clippedCount = 0;
      for (let index = 0; index < voronoi.cells.length; index += 1) {
        const ring = clipRingToRect(voronoi.cellPolygon(index), WORLD);
        if (ring.length < 3) continue;
        clippedCount += 1;
        const data = pathForRing(ring, true);
        fillsLayer.append(
          svgEl("path", {
            d: data,
            "fill-rule": "evenodd",
            fill: heatColor(
              voronoi.cells.length > 1 ? index / (voronoi.cells.length - 1) : 0.5,
            ),
            opacity: 0.16,
            stroke: "none",
          }),
        );
        linesLayer.append(
          svgEl("path", {
            d: data,
            fill: "none",
            stroke: VORONOI_COLOR,
            "stroke-width": 1,
            "stroke-linejoin": "round",
            opacity: 0.85,
          }),
        );
        const site = voronoi.cells[index].site;
        const sitePx = stage.toPx(site[0], site[1]);
        labelsLayer.append(
          haloText(sitePx.x + 6, sitePx.y + 11, g.siteIds[index] ?? `#${index}`, {
            size: 8.5,
            fill: "#aab3ff",
            weight: 600,
            mono: true,
            anchor: "start",
          }),
        );
      }
      hud.push({
        text: `Voronoi → ${voronoi.cells.length} cells (${clippedCount} clipped to the view box)`,
        color: VORONOI_COLOR,
      });
    }

    /* Delaunay triangles and edges (solver.delaunay) */
    if (g.delaunay !== null && shows("delaunay")) {
      const delaunay = g.delaunay;
      for (const triangle of delaunay.triangles) {
        const data = pathForRing(triangle.points, true);
        fillsLayer.append(
          svgEl("path", {
            d: data,
            fill: VORONOI_COLOR,
            opacity: 0.1,
            stroke: "none",
          }),
        );
      }
      for (const [a, b] of delaunay.edges()) {
        const siteA = delaunay.sites[a];
        const siteB = delaunay.sites[b];
        if (!siteA || !siteB) continue;
        const from = stage.toPx(siteA[0], siteA[1]);
        const to = stage.toPx(siteB[0], siteB[1]);
        linesLayer.append(
          svgEl("line", {
            x1: from.x,
            y1: from.y,
            x2: to.x,
            y2: to.y,
            stroke: VORONOI_COLOR,
            "stroke-width": 0.9,
            opacity: 0.8,
          }),
        );
      }
      if (state.overlay.circum) {
        for (const triangle of delaunay.triangles) {
          const centre = stage.toPx(triangle.circumcenter[0], triangle.circumcenter[1]);
          pointsLayer.append(
            svgEl("circle", {
              cx: centre.x,
              cy: centre.y,
              r: 2.4,
              fill: theme.hot,
              opacity: 0.75,
            }),
          );
        }
      }
      hud.push({
        text: `Delaunay → ${delaunay.triangleCount} triangles · ${delaunay.edgeCount} edges${
          state.overlay.circum ? " · circumcenters drawn" : ""
        }`,
        color: VORONOI_COLOR,
      });
    }

    /* Convex hull (solver.hull) */
    if (g.hull.length > 0 && shows("hull")) {
      if (g.hull.length >= 2) {
        const data = pathForRing(g.hull, true);
        fillsLayer.append(
          svgEl("path", {
            d: data,
            "fill-rule": "evenodd",
            fill: theme.accent,
            opacity: 0.1,
            stroke: "none",
          }),
        );
        linesLayer.append(
          svgEl("path", {
            d: data,
            fill: "none",
            stroke: theme.accent,
            "stroke-width": 2.2,
            "stroke-linejoin": "round",
          }),
        );
      }
      for (const hullPoint of g.hull) {
        const pointPx = stage.toPx(hullPoint[0], hullPoint[1]);
        pointsLayer.append(
          svgEl("circle", {
            cx: pointPx.x,
            cy: pointPx.y,
            r: 6.5,
            fill: "none",
            stroke: theme.accent,
            "stroke-width": 1.4,
            opacity: 0.9,
          }),
        );
      }
      hud.push({
        text: `Convex hull → ${g.hull.length} vertices · area ${fmt(
          g.hullArea,
        )} · perimeter ${fmt(g.hullPerimeter)}`,
        color: theme.accent,
      });
    }

    /* Closest pair (solver.closestPair) */
    if (g.closest !== null && shows("closest")) {
      const from = stage.toPx(g.closest.a[0], g.closest.a[1]);
      const to = stage.toPx(g.closest.b[0], g.closest.b[1]);
      linesLayer.append(
        svgEl("line", {
          x1: from.x,
          y1: from.y,
          x2: to.x,
          y2: to.y,
          stroke: theme.hot,
          "stroke-width": 1.8,
          "stroke-dasharray": "7 5",
        }),
      );
      pointsLayer.append(
        svgEl("circle", {
          cx: from.x,
          cy: from.y,
          r: 8,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1.8,
        }),
        svgEl("circle", {
          cx: to.x,
          cy: to.y,
          r: 8,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1.8,
        }),
      );
      const pairLabel = `${g.closestIds?.a ?? "?"}–${g.closestIds?.b ?? "?"} · ${fmt(
        g.closest.distance,
      )}`;
      labelsLayer.append(
        haloText((from.x + to.x) / 2, (from.y + to.y) / 2 - 12, pairLabel, {
          size: 10,
          fill: theme.hot,
          weight: 700,
        }),
      );
      hud.push({
        text: `Closest pair → ${g.closestIds?.a ?? "?"}–${g.closestIds?.b ?? "?"} · distance ${fmt(
          g.closest.distance,
        )}`,
        color: theme.hot,
      });
    }

    /* Diameter (solver.diameter, rotating calipers) */
    if (g.diameter !== null && g.points.length >= 2 && shows("diameter")) {
      const from = stage.toPx(g.diameter.a[0], g.diameter.a[1]);
      const to = stage.toPx(g.diameter.b[0], g.diameter.b[1]);
      linesLayer.append(
        svgEl("line", {
          x1: from.x,
          y1: from.y,
          x2: to.x,
          y2: to.y,
          stroke: theme.good,
          "stroke-width": 1.8,
          "stroke-dasharray": "2 5",
        }),
      );
      pointsLayer.append(
        svgEl("circle", {
          cx: from.x,
          cy: from.y,
          r: 7.5,
          fill: "none",
          stroke: theme.good,
          "stroke-width": 1.6,
        }),
        svgEl("circle", {
          cx: to.x,
          cy: to.y,
          r: 7.5,
          fill: "none",
          stroke: theme.good,
          "stroke-width": 1.6,
        }),
      );
      labelsLayer.append(
        haloText(
          (from.x + to.x) / 2,
          (from.y + to.y) / 2 + 13,
          `diameter ${fmt(g.diameter.distance)}`,
          { size: 10, fill: theme.good, weight: 700 },
        ),
      );
      hud.push({
        text: `Diameter → ${fmt(g.diameter.distance)}${
          g.diameterIds !== null ? ` between ${g.diameterIds.a} and ${g.diameterIds.b}` : ""
        }`,
        color: theme.good,
      });
    }

    /* Minimum width (solver.width; support edge selected in the UI) */
    if (g.points.length >= 3 && shows("width")) {
      const support = minimumWidthSupport(g.hull);
      if (support !== null) {
        const edgeX = support.b[0] - support.a[0];
        const edgeY = support.b[1] - support.a[1];
        const edgeLength = Math.hypot(edgeX, edgeY);
        if (edgeLength > 1e-12) {
          const ux = edgeX / edgeLength;
          const uy = edgeY / edgeLength;
          const reach = WORLD.width * 2;
          const p1: Point2D = [support.a[0] - ux * reach, support.a[1] - uy * reach];
          const p2: Point2D = [support.b[0] + ux * reach, support.b[1] + uy * reach];
          const p3: Point2D = [p2[0] + support.offset[0], p2[1] + support.offset[1]];
          const p4: Point2D = [p1[0] + support.offset[0], p1[1] + support.offset[1]];
          const strip = clipRingToRect([p1, p2, p3, p4], WORLD);
          if (strip.length >= 3) {
            fillsLayer.append(
              svgEl("path", {
                d: pathForRing(strip, true),
                "fill-rule": "evenodd",
                fill: theme.good,
                opacity: 0.08,
                stroke: "none",
              }),
            );
          }
          for (const [a, b] of [
            [p1, p2],
            [p4, p3],
          ] as Array<[Point2D, Point2D]>) {
            const from = stage.toPx(a[0], a[1]);
            const to = stage.toPx(b[0], b[1]);
            linesLayer.append(
              svgEl("line", {
                x1: from.x,
                y1: from.y,
                x2: to.x,
                y2: to.y,
                stroke: theme.good,
                "stroke-width": 1.2,
                "stroke-dasharray": "5 4",
                opacity: 0.9,
              }),
            );
          }
        }
        hud.push({
          text: `Minimum width → ${fmt(
            g.width,
          )} · support edge projected by the UI, value from solver.width()`,
          color: theme.good,
        });
      }
    }

    /* Minimum-area bounding rectangle (solver.minimumAreaBoundingRectangle) */
    if (g.points.length >= 3 && shows("rectangle")) {
      const data = pathForRing(g.rectangle.corners, true);
      fillsLayer.append(
        svgEl("path", {
          d: data,
          "fill-rule": "evenodd",
          fill: theme.hot,
          opacity: 0.08,
          stroke: "none",
        }),
      );
      linesLayer.append(
        svgEl("path", {
          d: data,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1.6,
          "stroke-linejoin": "round",
          opacity: 0.95,
        }),
      );
      if (g.rectangleDegenerate) {
        hud.push({
          text: `Min-area rectangle → solver returned a degenerate rectangle (area ${fmt(
            g.rectangle.area,
          )}, height ${fmt(g.rectangle.height)}) while width() = ${fmt(g.width)}`,
          color: theme.bad,
        });
      } else {
        hud.push({
          text: `Min-area rectangle → area ${fmt(g.rectangle.area)} · ${fmt(
            g.rectangle.width,
          )} × ${fmt(g.rectangle.height)} at ${fmt((g.rectangle.angle * 180) / Math.PI, 1)}°`,
          color: theme.hot,
        });
      }
    }

    /* Query overlays (selected point) */
    if (g.selected !== null) {
      const selectedPx = stage.toPx(g.selected.point[0], g.selected.point[1]);
      const radiusStage = state.radius * Math.abs(stage.sx(1) - stage.sx(0));
      if (state.radius > 0) {
        fillsLayer.append(
          svgEl("circle", {
            cx: selectedPx.x,
            cy: selectedPx.y,
            r: radiusStage,
            fill: theme.accentSoft,
            opacity: 0.35,
            stroke: "none",
          }),
        );
        linesLayer.append(
          svgEl("circle", {
            cx: selectedPx.x,
            cy: selectedPx.y,
            r: radiusStage,
            fill: "none",
            stroke: theme.good,
            "stroke-width": 1.3,
            "stroke-dasharray": "5 4",
            opacity: 0.9,
          }),
        );
      }
      if (g.nearestOther !== null) {
        const target = stage.toPx(g.nearestOther.point[0], g.nearestOther.point[1]);
        linesLayer.append(
          svgEl("line", {
            x1: selectedPx.x,
            y1: selectedPx.y,
            x2: target.x,
            y2: target.y,
            stroke: theme.good,
            "stroke-width": 1.4,
            "stroke-dasharray": "2 4",
          }),
        );
        labelsLayer.append(
          haloText(
            (selectedPx.x + target.x) / 2,
            (selectedPx.y + target.y) / 2 + 12,
            `nearest ${g.nearestOther.id} · ${fmt(g.nearestOther.distance)}`,
            { size: 9.5, fill: theme.good, weight: 600 },
          ),
        );
      }
    }

    /* Base points */
    for (const entry of g.points) {
      const pointPx = stage.toPx(entry.point[0], entry.point[1]);
      const isHull = g.hullIds.has(entry.id);
      const isSelected = entry.id === state.selectedId;
      const dot = svgEl("circle", {
        cx: pointPx.x,
        cy: pointPx.y,
        r: isSelected ? 5 : isHull ? 4.4 : 3.4,
        fill: isSelected ? theme.hot : theme.accent,
        stroke: isSelected ? theme.text : isHull ? theme.hot : theme.panel,
        "stroke-width": isSelected ? 1.6 : isHull ? 1.5 : 1.2,
      });
      const title = svgEl("title");
      title.textContent = `${entry.id} · (${fmt(entry.point[0])}, ${fmt(
        entry.point[1],
      )})${isHull ? " · hull vertex" : ""}`;
      dot.append(title);
      pointsLayer.append(dot);
    }

    /* Within-ring hits and the selected marker sit above the dots */
    if (g.selected !== null) {
      for (const hit of g.withinList) {
        const hitPx = stage.toPx(hit.point[0], hit.point[1]);
        pointsLayer.append(
          svgEl("circle", {
            cx: hitPx.x,
            cy: hitPx.y,
            r: 6.5,
            fill: "none",
            stroke: theme.good,
            "stroke-width": 1.2,
            opacity: 0.85,
          }),
        );
      }
      const selectedPx = stage.toPx(g.selected.point[0], g.selected.point[1]);
      pointsLayer.append(
        svgEl("circle", {
          cx: selectedPx.x,
          cy: selectedPx.y,
          r: 9.5,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1.6,
        }),
      );
      if (g.location !== null) {
        hud.push({
          text: `locate(${fmtPoint(g.selected.point)}) → ${
            g.location.regions.length > 0
              ? g.location.regions.join(", ")
              : "outside all regions"
          }`,
          color: g.location.regions.length > 0 ? theme.good : theme.muted,
        });
      }
      hud.push({
        text: `within(${fmt(state.radius)}) → ${g.withinList.length} other point${
          g.withinList.length === 1 ? "" : "s"
        } · nearest ${
          g.nearestOther !== null
            ? `${g.nearestOther.id} at ${fmt(g.nearestOther.distance)}`
            : "—"
        }`,
        color: theme.good,
      });
    }

    /* Polygon vertex handles */
    const drawPolygonHandles = (id: string, polygon: Polygon2D, color: string): void => {
      const ring = openRing(polygon.outer);
      ring.forEach((vertex, index) => {
        const vertexPx = stage.toPx(vertex[0], vertex[1]);
        const handle = svgEl("rect", {
          x: vertexPx.x - 4,
          y: vertexPx.y - 4,
          width: 8,
          height: 8,
          rx: 1.5,
          fill: theme.panel,
          stroke: color,
          "stroke-width": 1.4,
        });
        const title = svgEl("title");
        title.textContent = `region ${id} · vertex ${index} · drag to edit`;
        handle.append(title);
        handlesLayer.append(handle);
      });
    };
    if (g.polygonA !== null) drawPolygonHandles("a", g.polygonA, theme.accent);
    if (g.polygonB !== null) drawPolygonHandles("b", g.polygonB, theme.hot);

    /* Drag ghost */
    if (drag !== null && dragPos !== null) {
      const ghost = stage.toPx(dragPos[0], dragPos[1]);
      const origin = stage.toPx(drag.original[0], drag.original[1]);
      linesLayer.append(
        svgEl("line", {
          x1: origin.x,
          y1: origin.y,
          x2: ghost.x,
          y2: ghost.y,
          stroke: theme.hot,
          "stroke-width": 1,
          "stroke-dasharray": "3 3",
          opacity: 0.7,
        }),
      );
      if (drag.kind === "point") {
        handlesLayer.append(
          svgEl("circle", {
            cx: ghost.x,
            cy: ghost.y,
            r: 5,
            fill: theme.hot,
            stroke: theme.text,
            "stroke-width": 1.5,
          }),
        );
      } else {
        handlesLayer.append(
          svgEl("rect", {
            x: ghost.x - 5,
            y: ghost.y - 5,
            width: 10,
            height: 10,
            rx: 2,
            fill: drag.id === "a" ? theme.accent : theme.hot,
            stroke: theme.text,
            "stroke-width": 1.4,
          }),
        );
      }
    }

    /* Point labels */
    const labelIds = new Set<string>();
    if (g.points.length <= 18) {
      for (const entry of g.points) labelIds.add(entry.id);
    }
    for (const id of g.hullIds) labelIds.add(id);
    if (g.selected !== null) labelIds.add(g.selected.id);
    if (g.nearestOther !== null) labelIds.add(g.nearestOther.id);
    if (g.closestIds !== null) {
      labelIds.add(g.closestIds.a);
      labelIds.add(g.closestIds.b);
    }
    if (g.diameterIds !== null) {
      labelIds.add(g.diameterIds.a);
      labelIds.add(g.diameterIds.b);
    }
    for (const entry of g.points) {
      if (!labelIds.has(entry.id)) continue;
      const pointPx = stage.toPx(entry.point[0], entry.point[1]);
      const color =
        entry.id === state.selectedId
          ? theme.hot
          : g.closestIds !== null &&
              (g.closestIds.a === entry.id || g.closestIds.b === entry.id)
            ? theme.hot
            : g.diameterIds !== null &&
                (g.diameterIds.a === entry.id || g.diameterIds.b === entry.id)
              ? theme.good
              : g.hullIds.has(entry.id)
                ? theme.accent
                : theme.muted;
      labelsLayer.append(
        haloText(pointPx.x + 6, pointPx.y - 8, entry.id, {
          size: 9,
          fill: color,
          weight: 600,
          mono: true,
          anchor: "start",
        }),
      );
    }

    /* HUD summary lines in the top-left */
    hud.forEach((line, index) => {
      labelsLayer.append(
        haloText(STAGE_PADDING + 10, 16 + index * 13, line.text, {
          size: 10.5,
          fill: line.color,
          weight: 600,
          anchor: "start",
        }),
      );
    });
  }

  /* ======================================================================== */
  /* Selection, editing, queries                                              */
  /* ======================================================================== */

  function setMessage(text: string, tone: Tone = "muted"): void {
    state.message = text;
    state.messageTone = tone;
  }

  function eventToWorld(event: MouseEvent): Point2D | null {
    const ctm = stage.svg.getScreenCTM();
    if (!ctm) return null;
    const point = stage.svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const mapped = point.matrixTransform(ctm.inverse());
    const world = stage.fromPx(mapped.x, mapped.y);
    return [world.x, world.y];
  }

  function screenScale(): number {
    const width = stage.svg.getBoundingClientRect().width;
    return width > 0 ? width / stage.width : 1;
  }

  function handleRadiusWorld(): number {
    const usable = stage.width - 2 * STAGE_PADDING;
    // 10 screen pixels converted to viewBox units, then to world units.
    return (10 / Math.max(0.15, screenScale())) * (WORLD.width / Math.max(1, usable));
  }

  function pickHandle(world: Point2D): { kind: "point" | "polygon"; id: string; vertex: number; point: Point2D } | null {
    const threshold = handleRadiusWorld();
    let bestPoint: { id: string; distance: number; point: Point2D } | null = null;
    for (const entry of state.solver.toArray()) {
      const distance = Math.hypot(entry.point[0] - world[0], entry.point[1] - world[1]);
      if (distance <= threshold && (bestPoint === null || distance < bestPoint.distance)) {
        bestPoint = { id: entry.id, distance, point: entry.point };
      }
    }
    let bestVertex:
      | { id: string; vertex: number; distance: number; point: Point2D }
      | null = null;
    for (const polygonId of ["a", "b"]) {
      const polygon = state.solver.getPolygon(polygonId);
      if (!polygon) continue;
      const ring = openRing(polygon.outer);
      for (let index = 0; index < ring.length; index += 1) {
        const vertex = ring[index];
        const distance = Math.hypot(vertex[0] - world[0], vertex[1] - world[1]);
        if (
          distance <= threshold * 0.9 &&
          (bestVertex === null || distance < bestVertex.distance)
        ) {
          bestVertex = { id: polygonId, vertex: index, distance, point: vertex };
        }
      }
    }
    if (bestPoint !== null && bestVertex !== null) {
      if (bestPoint.distance <= bestVertex.distance) {
        return { kind: "point", id: bestPoint.id, vertex: -1, point: bestPoint.point };
      }
      return {
        kind: "polygon",
        id: bestVertex.id,
        vertex: bestVertex.vertex,
        point: bestVertex.point,
      };
    }
    if (bestPoint !== null) {
      return { kind: "point", id: bestPoint.id, vertex: -1, point: bestPoint.point };
    }
    if (bestVertex !== null) {
      return {
        kind: "polygon",
        id: bestVertex.id,
        vertex: bestVertex.vertex,
        point: bestVertex.point,
      };
    }
    return null;
  }

  function selectPoint(id: string): void {
    const entry = state.solver.getPoint(id);
    if (!entry) return;
    if (state.selectedId === id) return;
    state.selectedId = id;
    state.message = `Selected ${id} at ${fmtPoint(entry.point)}`;
    state.messageTone = "accent";
    wb.log.append(`selected ${id} · query nearest / within(${fmt(state.radius)}) / locate`, "accent");
    render();
  }

  function addPointAt(world: Point2D): void {
    const x = round2(clamp(world[0], WORLD.x + 0.2, WORLD.x + WORLD.width - 0.2));
    const y = round2(clamp(world[1], WORLD.y + 0.2, WORLD.y + WORLD.height - 0.2));
    const id = nextPointId();
    try {
      state.solver.addPoint([x, y], id);
    } catch (error) {
      setMessage(`Could not add point — ${errorMessage(error)}`, "bad");
      wb.log.append(`addPoint failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    cancelWalk();
    state.selectedId = id;
    state.message = `Added ${id} at (${fmt(x)}, ${fmt(y)}) — selected`;
    state.messageTone = "good";
    wb.log.append(
      `addPoint([${fmt(x)}, ${fmt(y)}], "${id}") · ${state.solver.pointIds().length} points`,
      "good",
    );
    render();
  }

  function deleteSelected(): void {
    const id = state.selectedId;
    if (id === null) {
      setMessage("Select a point first (click a dot), then delete it.", "muted");
      render();
      return;
    }
    let removed = false;
    try {
      removed = state.solver.removePoint(id);
    } catch (error) {
      setMessage(`Could not delete point — ${errorMessage(error)}`, "bad");
      wb.log.append(`removePoint failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    if (!removed) {
      state.selectedId = null;
      setMessage(`${id} was already gone.`, "muted");
      render();
      return;
    }
    cancelWalk();
    state.selectedId = null;
    state.message = `Deleted ${id}`;
    state.messageTone = "hot";
    wb.log.append(
      `removePoint("${id}") · ${state.solver.pointIds().length} points`,
      "hot",
    );
    render();
  }

  function clearPoints(): void {
    const ids = state.solver.pointIds();
    if (ids.length === 0) {
      setMessage("No points to clear.", "muted");
      render();
      return;
    }
    for (const id of ids) state.solver.removePoint(id);
    cancelWalk();
    state.selectedId = null;
    state.message = `Cleared ${ids.length} point${ids.length === 1 ? "" : "s"} (polygon regions kept)`;
    state.messageTone = "hot";
    wb.log.append(`cleared ${ids.length} points via removePoint (polygons kept)`, "hot");
    render();
  }

  function commitDrag(info: DragInfo): void {
    const x = round2(clamp(info.current[0], WORLD.x + 0.1, WORLD.x + WORLD.width - 0.1));
    const y = round2(clamp(info.current[1], WORLD.y + 0.1, WORLD.y + WORLD.height - 0.1));
    if (info.kind === "point") {
      const removed = state.solver.removePoint(info.id);
      if (!removed) {
        setMessage(`Could not move ${info.id} — point is gone.`, "bad");
        render();
        return;
      }
      try {
        state.solver.addPoint([x, y], info.id);
      } catch (error) {
        try {
          state.solver.addPoint(info.original, info.id);
        } catch {
          // Best effort restore; the render below reports the current state either way.
        }
        setMessage(`Could not move ${info.id} — ${errorMessage(error)}`, "bad");
        wb.log.append(`move ${info.id} failed: ${errorMessage(error)}`, "bad");
        render();
        return;
      }
      cancelWalk();
      state.selectedId = info.id;
      state.message = `Moved ${info.id} to (${fmt(x)}, ${fmt(y)})`;
      state.messageTone = "accent";
      wb.log.append(
        `move ${info.id} → removePoint + addPoint([${fmt(x)}, ${fmt(y)}], "${info.id}") (solver has no updatePoint)`,
        "accent",
      );
      render();
      return;
    }

    const polygon = state.solver.getPolygon(info.id);
    if (!polygon) {
      setMessage(`Region ${info.id} is gone.`, "bad");
      render();
      return;
    }
    const ring = openRing(polygon.outer).map((point) => [point[0], point[1]] as Point2D);
    if (info.vertex < 0 || info.vertex >= ring.length) {
      render();
      return;
    }
    ring[info.vertex] = [x, y];
    try {
      state.solver.addPolygon(info.id, ring);
    } catch (error) {
      setMessage(`Could not edit region ${info.id} — ${errorMessage(error)}`, "bad");
      wb.log.append(`addPolygon("${info.id}", edited ring) failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    cancelWalk();
    state.message = `Moved region ${info.id} vertex ${info.vertex} to (${fmt(x)}, ${fmt(y)})`;
    state.messageTone = "accent";
    wb.log.append(
      `edit region ${info.id} · vertex ${info.vertex} → (${fmt(x)}, ${fmt(y)}) via addPolygon`,
      "accent",
    );
    render();
  }

  /* --------------------------- pointer handlers --------------------------- */

  function onStagePointerDown(event: PointerEvent): void {
    if (event.button !== 0) return;
    const world = eventToWorld(event);
    if (!world) return;
    const hit = pickHandle(world);
    if (hit === null) return;
    drag = {
      kind: hit.kind,
      id: hit.id,
      vertex: hit.vertex,
      original: hit.point,
      clientX: event.clientX,
      clientY: event.clientY,
      moved: false,
      current: hit.point,
    };
    dragPos = null;
  }

  function onStageClick(event: MouseEvent): void {
    if (suppressClick) {
      suppressClick = false;
      return;
    }
    const world = eventToWorld(event);
    if (!world) return;
    if (
      world[0] < WORLD.x ||
      world[0] > WORLD.x + WORLD.width ||
      world[1] < WORLD.y ||
      world[1] > WORLD.y + WORLD.height
    ) {
      return;
    }
    const hit = pickHandle(world);
    if (hit !== null) {
      if (hit.kind === "point") selectPoint(hit.id);
      return;
    }
    addPointAt(world);
  }

  function onWindowPointerMove(event: PointerEvent): void {
    if (drag === null) return;
    if (!drag.moved) {
      const dx = event.clientX - drag.clientX;
      const dy = event.clientY - drag.clientY;
      if (Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
    }
    const world = eventToWorld(event);
    if (!world) return;
    drag.current = [world[0], world[1]];
    dragPos = drag.current;
    render();
  }

  function onWindowPointerUp(): void {
    if (drag === null) return;
    const finished = drag;
    drag = null;
    dragPos = null;
    if (!finished.moved) return;
    commitDrag(finished);
    suppressClick = true;
    window.setTimeout(() => {
      suppressClick = false;
    }, 0);
  }

  function onWindowPointerCancel(): void {
    if (drag === null) return;
    drag = null;
    dragPos = null;
    render();
  }

  function onWindowKeyDown(event: KeyboardEvent): void {
    const target = event.target as HTMLElement | null;
    if (
      target !== null &&
      (target.tagName === "INPUT" ||
        target.tagName === "SELECT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable)
    ) {
      return;
    }
    if (event.key === "Delete" || event.key === "Backspace") {
      if (state.selectedId !== null) {
        event.preventDefault();
        deleteSelected();
      }
    } else if (event.key === "Escape" && state.selectedId !== null) {
      event.preventDefault();
      state.selectedId = null;
      state.message = "Selection cleared";
      state.messageTone = "muted";
      wb.log.append("selection cleared (Escape)", "muted");
      render();
    }
  }

  /* ======================================================================== */
  /* Walk transport                                                           */
  /* ======================================================================== */

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function cancelWalk(): void {
    if (state.walk !== null) {
      state.walk = null;
      stopPlayback();
    }
  }

  function prepareWalk(): boolean {
    const { walkItems } = computeGeometry();
    if (walkItems.length === 0) {
      wb.transport?.setPlaying(false);
      wb.transport?.setStatus("No computed outputs to walk yet", "muted");
      return false;
    }
    state.walk = { step: 0, items: walkItems };
    return true;
  }

  function advanceWalk(log: boolean): boolean {
    const walk = state.walk;
    if (walk === null || walk.step >= walk.items.length) return false;
    walk.step += 1;
    const item = walk.items[walk.step - 1];
    if (log && item) {
      wb.log.append(
        `result walk ${walk.step}/${walk.items.length} · ${item.label} · presentation of a one-shot result`,
        "accent",
      );
    }
    render();
    return true;
  }

  function playWalk(): void {
    if (state.walk === null || state.walk.step >= state.walk.items.length) {
      state.walk = null;
      if (!prepareWalk()) {
        wb.transport?.setPlaying(false);
        render();
        return;
      }
    }
    wb.transport?.setPlaying(true);
    ticker?.start();
    wb.log.append(
      "play · presentation walk over one-shot results (no incremental algorithm exposed)",
      "accent",
    );
    render();
  }

  function pauseWalk(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.log.append("paused presentation walk", "muted");
    render();
  }

  function stepWalk(): void {
    if (state.walk !== null && state.walk.step >= state.walk.items.length) {
      wb.transport?.setStatus(
        "Walk complete — press Reset to return to manual overlays",
        "muted",
      );
      return;
    }
    if (state.walk === null) {
      if (!prepareWalk()) {
        render();
        return;
      }
    }
    ticker?.stop();
    wb.transport?.setPlaying(false);
    advanceWalk(true);
  }

  function resetWalk(): void {
    stopPlayback();
    const hadWalk = state.walk !== null;
    state.walk = null;
    wb.log.append(
      hadWalk ? "reset — presentation walk cleared; overlays follow manual toggles" : "reset walk",
      "muted",
    );
    render();
  }

  function onTick(): void {
    const walk = state.walk;
    if (walk === null) {
      stopPlayback();
      return;
    }
    if (walk.step >= walk.items.length) {
      stopPlayback();
      return;
    }
    advanceWalk(true);
    if (state.walk !== null && state.walk.step >= state.walk.items.length) {
      stopPlayback();
      wb.log.append("presentation walk complete — all computed results revealed", "good");
      render();
    }
  }

  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    ticker?.setInterval(BASE_TICK_MS / speed);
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

export const computationalGeometryApp: AppDefinition = {
  id: "computational-geometry",
  code: "A9",
  name: "Computational Geometry",
  tagline: APP_TAGLINE,
  summary: APP_SUMMARY,
  useCases: APP_USE_CASES,
  solver: "ComputationalGeometrySolver",
  mount(host) {
    return mountComputationalGeometry(host);
  },
};
