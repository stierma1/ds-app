/**
 * A6 — Graphics workbench.
 *
 * Every 3-D position drawn here comes from `GraphicsSolver`: `worldTriangles()` for geometry,
 * `worldBounds()` for labels, `cull()` for the cull split, `bspOrder()`/`visibility()` for the
 * painter-order walk, `cast()`/`trace()` for rays, `particleNeighbors()`/`particlesWithin()` for
 * neighbours and `subdivideMesh()`/`decimateMesh()` for mesh edits. The perspective projection,
 * orbit camera, SVG drawing, grid and cull-frustum outline are client-side presentation — the
 * stage note says so. `RayTracer` exposes no per-query traversal counters, and the stage note says
 * that too instead of inventing them.
 */
import {
  GraphicsSolver,
  aabbCenter,
  addVec3,
  boxMesh,
  cameraRay,
  dotVec3,
  normalizeVec3,
  resolveCamera,
  scaleVec3,
  type Camera,
  type GraphicsAccelerator,
  type Material,
  type Particle,
  type ParticleFieldOptions,
  type ParticleInput,
  type ParticleNeighbor,
  type Ray,
  type RayHit,
  type RenderItem,
  type SceneNode,
  type Vec3,
  type WorldTriangle,
} from "@ds/applications/graphics/index.ts";
import {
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
  InspectorTableRow,
  LegendItem,
  StageHandle,
  Ticker,
  Tone,
  TransportHandle,
} from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Constants                                                                   */
/* -------------------------------------------------------------------------- */

const NAME = "Graphics";
const TAGLINE = "A real scene, a real camera, and the visibility pipeline on screen.";
const SUMMARY =
  "Build a small 3-D scene, orbit a perspective camera around it, then drive the real GraphicsSolver: frustum culling, a BSP painter-order walk, camera rays against the accelerator, spatial-hash particle neighbours and Loop subdivision / quadric decimation of a mesh.";
const USE_CASES =
  "Rendering engineers constantly ask which parts of a scene actually survive the visibility pipeline and why: which leaves a frustum test rejects, in what order a BSP emits triangles, whether a ray finds the triangle under a pixel, and how a spatial hash narrows a neighbour query. This workbench builds real scenes (a depth gallery, an instanced field, a particle cloud and an editable mesh), draws the solver's world triangles through an orbit camera, and steps the solver's culling, BSP, ray-tracing and particle queries. Each control calls the library rather than a mock, so the counts and ordering match what the solver returns.";

const STAGE_W = 800;
const STAGE_H = 520;
const STAGE_MIN_WIDTH = 560;
const FOV_Y = Math.PI / 3;
const CULL_SCALE_DEFAULT = 0.65;
const BASE_TICK_MS = 420;
const MAX_PARTICLE_STEPS = 60;
const PARTICLE_DT = 0.1;
const MAX_MESH_TRIANGLES = 600;
const ROOT_ID = "root";

const STAGE_NOTE =
  "The 3-D picture is reconstructed in SVG from real solver output: solver.worldTriangles() projected through the orbit camera (perspective, near-plane clipped, painter-sorted). The ground grid and the dashed cull-frustum boundary are UI guides. Culling calls solver.cull() on a camera whose FOV is the view FOV × the Cull FOV slider, so leaves outside the narrower frustum remain on screen as faint dashed triangles. The BSP walk uses solver.bspOrder(viewer, 'back-to-front') after buildBSP(); one transport step reveals one triangle of that order (split fragments are collapsed by the solver). Rays use cameraRay() + solver.cast(); the highlighted triangle, point and distance are the returned RayHit. Neighbours come from solver.particleNeighbors(id, r), cross-checked by particlesWithin(). Mesh edits call solver.subdivideMesh() and solver.decimateMesh(). RayTracer exposes accelerator, build method and triangleCount but no per-query visited-node or triangle-test counters, so no traversal statistics are shown.";

const STYLES = `
.a6-note { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.5; overflow-wrap: anywhere; }
.a6-cursor .wb-stage-svg { cursor: grab; touch-action: none; }
.a6-cursor .wb-stage-svg:active { cursor: grabbing; }
`;

/* -------------------------------------------------------------------------- */
/* Small types and module helpers                                              */
/* -------------------------------------------------------------------------- */

interface CamState {
  target: Vec3;
  radius: number;
  yaw: number;
  pitch: number;
  fovY: number;
}

interface PresetMeta {
  readonly particleInputs: readonly ParticleInput[];
  readonly selectedNodeId: string | null;
  readonly selectedParticleId: string | null;
}

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly particle: boolean;
  readonly camera: CamState;
  readonly particleOptions?: ParticleFieldOptions;
  readonly build: (solver: GraphicsSolver) => PresetMeta;
}

interface State {
  preset: Preset;
  solver: GraphicsSolver;
  cam: CamState;
  cullEnabled: boolean;
  cullScale: number;
  stepMode: "bsp" | "particles";
  accelerator: GraphicsAccelerator;
  bspOrder: { order: WorldTriangle[]; viewer: Vec3; version: number } | null;
  bspStep: number;
  particleSteps: number;
  particleInputs: readonly ParticleInput[];
  selectedNodeId: string | null;
  selectedParticleId: string | null;
  neighborRadius: number;
  ray: { ray: Ray; hit?: RayHit } | null;
  speed: number;
}

interface Basis {
  readonly position: Vec3;
  readonly forward: Vec3;
  readonly right: Vec3;
  readonly up: Vec3;
  readonly near: number;
  readonly tanX: number;
  readonly tanY: number;
}

interface ViewPoint {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

interface Neighborhood {
  readonly selected: Particle | null;
  readonly neighbors: ParticleNeighbor[];
  readonly neighborIds: Set<string>;
  readonly within: number;
}

interface Frame {
  readonly camera: Camera;
  readonly basis: Basis;
  readonly triangles: WorldTriangle[];
  readonly visibleNodes: Set<string> | null;
  readonly visibleLeaves: number;
  readonly totalLeaves: number;
  readonly drawn: number;
  readonly bsp: { order: WorldTriangle[]; step: number } | null;
  readonly neighborhood: Neighborhood;
  readonly ray: { ray: Ray; hit?: RayHit } | null;
}

const MATERIALS: readonly Material[] = [
  { id: "blue", color: [0.16, 0.45, 1.0] },
  { id: "orange", color: [1.0, 0.42, 0.1] },
  { id: "green", color: [0.18, 0.78, 0.38] },
  { id: "purple", color: [0.58, 0.34, 1.0] },
  { id: "teal", color: [0.12, 0.78, 0.74] },
  { id: "red", color: [1.0, 0.3, 0.28] },
  { id: "slate", color: [0.36, 0.43, 0.52] },
  { id: "gold", color: [1.0, 0.72, 0.2] },
];
const FALLBACK_COLOR: Vec3 = [0.36, 0.62, 0.9];
const LIGHT_DIR: Vec3 = normalizeVec3([0.45, 0.8, 0.4]);
const LEGEND: readonly LegendItem[] = [
  { label: "world triangle (lit)", color: theme.accent, shape: "square" },
  { label: "culled by solver.cull()", color: theme.faint, shape: "square" },
  { label: "current BSP item", color: theme.hot, shape: "line" },
  { label: "ray / hit", color: theme.bad, shape: "dashed" },
  { label: "particle / neighbour", color: theme.good, shape: "dot" },
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fmtVec(value: Vec3): string {
  return `${value[0].toFixed(2)}, ${value[1].toFixed(2)}, ${value[2].toFixed(2)}`;
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function sameVec(a: Vec3, b: Vec3): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

function cameraSpec(target: Vec3, radius: number, yaw: number, pitch: number): CamState {
  return { target, radius, yaw, pitch, fovY: FOV_Y };
}

function cloneCam(cam: CamState): CamState {
  return { ...cam, target: [cam.target[0], cam.target[1], cam.target[2]] };
}

function orbitPosition(cam: CamState): Vec3 {
  const cp = Math.cos(cam.pitch);
  return [
    cam.target[0] + cam.radius * cp * Math.sin(cam.yaw),
    cam.target[1] + cam.radius * Math.sin(cam.pitch),
    cam.target[2] + cam.radius * cp * Math.cos(cam.yaw),
  ];
}

function makeCamera(cam: CamState): Camera {
  return {
    position: orbitPosition(cam),
    target: cam.target,
    up: [0, 1, 0],
    fovY: cam.fovY,
    aspect: STAGE_W / STAGE_H,
    near: 0.1,
    far: 200,
  };
}

function cullCameraFor(cam: CamState, scale: number): Camera {
  return { ...makeCamera(cam), fovY: cam.fovY * scale };
}

function basisFor(camera: Camera): Basis {
  const resolved = resolveCamera(camera);
  const tanY = Math.tan(resolved.fovY / 2);
  return {
    position: resolved.position,
    forward: resolved.forward,
    right: resolved.right,
    up: resolved.up,
    near: resolved.near,
    tanY,
    tanX: tanY * resolved.aspect,
  };
}

function toView(point: Vec3, basis: Basis): ViewPoint {
  const dx = point[0] - basis.position[0];
  const dy = point[1] - basis.position[1];
  const dz = point[2] - basis.position[2];
  return {
    x: dx * basis.right[0] + dy * basis.right[1] + dz * basis.right[2],
    y: dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2],
    z: dx * basis.forward[0] + dy * basis.forward[1] + dz * basis.forward[2],
  };
}

function viewToScreen(view: ViewPoint, basis: Basis): ViewPoint {
  return {
    x: STAGE_W / 2 + (view.x / (view.z * basis.tanX)) * (STAGE_W / 2),
    y: STAGE_H / 2 - (view.y / (view.z * basis.tanY)) * (STAGE_H / 2),
    z: view.z,
  };
}

function clipNear(polygon: readonly ViewPoint[], near: number): ViewPoint[] {
  const out: ViewPoint[] = [];
  for (let index = 0; index < polygon.length; index += 1) {
    const current = polygon[index];
    const next = polygon[(index + 1) % polygon.length];
    const currentInside = current.z >= near;
    const nextInside = next.z >= near;
    if (currentInside) out.push(current);
    if (currentInside !== nextInside) {
      const t = (near - current.z) / (next.z - current.z);
      out.push({
        x: current.x + (next.x - current.x) * t,
        y: current.y + (next.y - current.y) * t,
        z: near,
      });
    }
  }
  return out;
}

function projectPoint(
  point: Vec3,
  basis: Basis,
): { x: number; y: number; z: number } | null {
  const view = toView(point, basis);
  if (view.z < basis.near) return null;
  const screen = viewToScreen(view, basis);
  if (!Number.isFinite(screen.x) || !Number.isFinite(screen.y)) return null;
  return screen;
}

function projectSegment(
  a: Vec3,
  b: Vec3,
  basis: Basis,
): [[number, number], [number, number]] | null {
  let va = toView(a, basis);
  let vb = toView(b, basis);
  if (va.z < basis.near && vb.z < basis.near) return null;
  if (va.z < basis.near) {
    const t = (basis.near - va.z) / (vb.z - va.z);
    va = { x: va.x + (vb.x - va.x) * t, y: va.y + (vb.y - va.y) * t, z: basis.near };
  } else if (vb.z < basis.near) {
    const t = (basis.near - vb.z) / (va.z - vb.z);
    vb = { x: vb.x + (va.x - vb.x) * t, y: vb.y + (va.y - vb.y) * t, z: basis.near };
  }
  const pa = viewToScreen(va, basis);
  const pb = viewToScreen(vb, basis);
  if (
    !Number.isFinite(pa.x) ||
    !Number.isFinite(pa.y) ||
    !Number.isFinite(pb.x) ||
    !Number.isFinite(pb.y)
  ) {
    return null;
  }
  return [
    [pa.x, pa.y],
    [pb.x, pb.y],
  ];
}

interface ProjectedTriangle {
  readonly triangle: WorldTriangle;
  readonly points: [number, number][];
  readonly depth: number;
}

function projectTriangle(triangle: WorldTriangle, basis: Basis): ProjectedTriangle | null {
  const polygon = [triangle.a, triangle.b, triangle.c].map((point) => toView(point, basis));
  const clipped = clipNear(polygon, basis.near);
  if (clipped.length < 3) return null;
  const points: [number, number][] = [];
  let depth = 0;
  for (const view of clipped) {
    const screen = viewToScreen(view, basis);
    if (!Number.isFinite(screen.x) || !Number.isFinite(screen.y)) return null;
    points.push([screen.x, screen.y]);
    depth += view.z;
  }
  return { triangle, points, depth: depth / clipped.length };
}

function srgbByte(channel: number): number {
  const linear = clamp(channel, 0, 1);
  const encoded =
    linear <= 0.0031308 ? 12.92 * linear : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
  return Math.round(clamp(encoded, 0, 1) * 255);
}

function shade(base: Vec3, normal: Vec3): string {
  const lambert = Math.abs(dotVec3(normal, LIGHT_DIR));
  const light = 0.34 + 0.66 * lambert;
  return `rgb(${srgbByte(base[0] * light)}, ${srgbByte(base[1] * light)}, ${srgbByte(base[2] * light)})`;
}

function polygonEl(
  points: readonly [number, number][],
  attrs: Record<string, string | number | undefined | null>,
): SVGPolygonElement {
  return svgEl("polygon", {
    points: points.map(([x, y]) => `${round1(x)},${round1(y)}`).join(" "),
    ...attrs,
  });
}

function lineEl(
  layer: SVGGElement,
  segment: [[number, number], [number, number]],
  stroke: string,
  width: number,
  opacity: number,
  dash?: string,
): void {
  layer.append(
    svgEl("line", {
      x1: round1(segment[0][0]),
      y1: round1(segment[0][1]),
      x2: round1(segment[1][0]),
      y2: round1(segment[1][1]),
      stroke,
      "stroke-width": width,
      opacity,
      "stroke-dasharray": dash,
    }),
  );
}

function addLabel(layer: SVGGElement, x: number, y: number, text: string, fill: string): void {
  layer.append(
    svgEl(
      "text",
      {
        x: round1(x),
        y: round1(y),
        fill,
        "font-family": theme.mono,
        "font-size": 11,
        "text-anchor": "middle",
        "paint-order": "stroke",
        stroke: "#0a1119",
        "stroke-width": 3,
        "stroke-linejoin": "round",
      },
      [text],
    ),
  );
}

/* -------------------------------------------------------------------------- */
/* Presets                                                                     */
/* -------------------------------------------------------------------------- */

function registerMaterials(solver: GraphicsSolver): void {
  for (const material of MATERIALS) solver.addMaterial(material);
}

function addBox(
  solver: GraphicsSolver,
  id: string,
  size: Vec3 | number,
  center: Vec3,
  materialId: string,
): SceneNode {
  return solver.addMesh(boxMesh({ id: `mesh-${id}`, size, materialId }), {
    id,
    name: id,
    transform: { translate: center },
  });
}

function bestParticleForQuery(solver: GraphicsSolver, radius: number): string | null {
  let best: string | null = null;
  let bestCount = -1;
  for (const particle of solver.particles.toArray()) {
    let count = 0;
    try {
      count = solver.particleNeighbors(particle.id, radius).length;
    } catch {
      count = 0;
    }
    if (count > bestCount) {
      bestCount = count;
      best = particle.id;
    }
  }
  return best;
}

function buildGallery(solver: GraphicsSolver): PresetMeta {
  addBox(solver, "back-wall", [12, 6, 0.3], [0, 3, -9.5], "slate");
  addBox(solver, "monolith", [1.6, 2.4, 1.6], [-3.2, 1.2, -2], "orange");
  addBox(solver, "cube", [1.2, 1.2, 1.2], [0, 0.6, -4], "blue");
  addBox(solver, "pillar", [0.7, 3.2, 0.7], [2.6, 1.6, -5], "green");
  addBox(solver, "slab", [2.4, 0.5, 1.8], [2.2, 0.25, -1.4], "purple");
  addBox(solver, "far-crate", [1.4, 1.4, 1.4], [-2.6, 0.7, -8.2], "teal");
  // Inside the full view but outside the default narrower cull frustum.
  addBox(solver, "edge-crate", [1, 1, 1], [9, 0.5, -7.2], "gold");
  // Behind the camera: always culled by the near plane.
  addBox(solver, "backstage", [1.2, 1.2, 1.2], [0, 0.6, 14], "red");
  return { particleInputs: [], selectedNodeId: "cube", selectedParticleId: null };
}

function buildInstancedField(solver: GraphicsSolver): PresetMeta {
  solver.addMesh(boxMesh({ id: "mesh-inst", size: 0.7, materialId: "blue" }), {
    id: "inst-source",
    name: "inst-source (hidden)",
    visible: false,
  });
  solver.addGroup({ id: "field", name: "field (group)" });
  const palette = ["blue", "teal", "green", "orange", "purple"];
  for (let ix = 0; ix < 5; ix += 1) {
    for (let iz = 0; iz < 5; iz += 1) {
      const x = (ix - 2) * 1.6;
      const z = (iz - 2) * 1.6;
      solver.instance("inst-source", {
        id: `inst-${ix}-${iz}`,
        name: `inst-${ix}-${iz}`,
        parent: "field",
        transform: { translate: [x, 0.35, z], rotate: [0, (ix + iz) * 0.11, 0] },
        materialId: palette[(ix + iz * 2) % palette.length],
      });
    }
  }
  return { particleInputs: [], selectedNodeId: "inst-2-2", selectedParticleId: null };
}

function buildParticleCloud(solver: GraphicsSolver): PresetMeta {
  addBox(solver, "pylon", [1.2, 2.2, 1.2], [-3.4, 1.1, -0.6], "blue");
  addBox(solver, "cabinet", [1.6, 1.2, 1.2], [3.4, 0.6, -1.6], "orange");
  const rng = mulberry32(20240607);
  const inputs: ParticleInput[] = [];
  for (let index = 0; index < 80; index += 1) {
    inputs.push({
      id: `p-${index + 1}`,
      position: [
        (rng() * 2 - 1) * 2.8,
        0.25 + rng() * 2.35,
        -3.8 + rng() * 4.2,
      ],
      velocity: [
        (rng() * 2 - 1) * 0.24,
        (rng() * 2 - 1) * 0.14,
        (rng() * 2 - 1) * 0.24,
      ],
      radius: 0.07 + rng() * 0.06,
    });
  }
  for (const input of inputs) solver.addParticle(input);
  const selected = bestParticleForQuery(solver, 1.1) ?? "p-1";
  return { particleInputs: inputs, selectedNodeId: null, selectedParticleId: selected };
}

function buildMeshLab(solver: GraphicsSolver): PresetMeta {
  addBox(solver, "crate", [2, 2, 2], [0, 1, 0], "blue");
  addBox(solver, "plinth", [2.8, 0.3, 2.8], [0, -0.15, 0], "slate");
  return { particleInputs: [], selectedNodeId: "crate", selectedParticleId: null };
}

const PRESETS: readonly Preset[] = [
  {
    id: "gallery",
    label: "Gallery (depth + cull margins)",
    description:
      "Seven boxes at different depths plus a back wall. The gold edge-crate is inside the full view but outside the default cull frustum; the red backstage box sits behind the camera. Toggle Culling or lower Cull FOV to see the real cull result.",
    particle: false,
    camera: cameraSpec([0, 1.2, -3], 14, 0.45, 0.32),
    build: buildGallery,
  },
  {
    id: "instanced",
    label: "Instanced field (25 instances)",
    description:
      "A hidden source box is instanced 25 times through one group. Geometry is shared, while every instance has its own transform and material — 300 world triangles drawn from solver.worldTriangles().",
    particle: false,
    camera: cameraSpec([0, 0.6, 0], 6.6, 0.55, 0.5),
    build: buildInstancedField,
  },
  {
    id: "particles",
    label: "Particle cloud (80 particles)",
    description:
      "80 particles in a spatial hash with 0.7 diameter, plus two landmark boxes for ray hits. The selected particle is picked by a real particleNeighbors() query; change Neighbour radius to widen or shrink the query sphere. Use Step / Step target to advance solver.stepParticles().",
    particle: true,
    camera: cameraSpec([0, 1.2, -1.2], 11.5, 0.42, 0.26),
    particleOptions: { diameter: 0.7 },
    build: buildParticleCloud,
  },
  {
    id: "meshlab",
    label: "Mesh lab (subdivide / decimate)",
    description:
      "A 12-triangle crate over a 12-triangle plinth. Select the crate in the scene graph, then Subdivide selected (Loop subdivision, kept under 600 triangles for drawing) or Decimate selected (quadric edge collapse to about 70%).",
    particle: false,
    camera: cameraSpec([0, 1, 0], 10, 0.6, 0.32),
    build: buildMeshLab,
  },
];

function buildPresetSolver(preset: Preset): { solver: GraphicsSolver; meta: PresetMeta } {
  const solver = new GraphicsSolver({
    accelerator: "bvh",
    build: "sah",
    cullBackfaces: false,
    bsp: { splitter: "best" },
    particles: preset.particleOptions,
  });
  registerMaterials(solver);
  const meta = preset.build(solver);
  return { solver, meta };
}

/* -------------------------------------------------------------------------- */
/* Mount                                                                       */
/* -------------------------------------------------------------------------- */

function mountGraphics(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];
  const initial = buildPresetSolver(initialPreset);
  const state: State = {
    preset: initialPreset,
    solver: initial.solver,
    cam: cloneCam(initialPreset.camera),
    cullEnabled: false,
    cullScale: CULL_SCALE_DEFAULT,
    stepMode: "bsp",
    accelerator: initial.solver.getRayTracerOptions().accelerator ?? "bvh",
    bspOrder: null,
    bspStep: 0,
    particleSteps: 0,
    particleInputs: initial.meta.particleInputs,
    selectedNodeId: initial.meta.selectedNodeId,
    selectedParticleId: initial.meta.selectedParticleId,
    neighborRadius: 1.1,
    ray: null,
    speed: 1,
  };

  const wb = createWorkbench(host, {
    code: "A6",
    name: NAME,
    tagline: TAGLINE,
    summary: SUMMARY,
    useCases: USE_CASES,
    solver: "GraphicsSolver",
    stageTitle: "3-D view",
    stageAside: "—",
    stageNote: STAGE_NOTE,
    statsTitle: "Graphics state",
    inspectorTitle: "Scene graph",
    inspectorAside: "click a node to select it",
    logTitle: "Graphics operations",
    logCap: 260,
    transport: {
      label: "BSP visibility walk",
      onPlay: () => run("Play", requestPlay),
      onPause: () => run("Pause", requestPause),
      onStep: () => transportStep(),
      onReset: () => run("Reset", resetRun),
      onSpeed: (speed) => run("Speed", () => setSpeed(speed)),
    },
    legend: LEGEND,
  });
  const transportMaybe = wb.transport;
  if (transportMaybe === null) {
    wb.dispose();
    throw new Error("A6 requires the workbench transport");
  }
  const transport: TransportHandle = transportMaybe;
  const styleEl = htmlEl("style", { text: STYLES, attrs: { "data-app": "graphics" } });
  document.head.append(styleEl);
  wb.addCleanup(() => styleEl.remove());
  wb.element.classList.add("a6-cursor");

  const messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  const scenarioNote = htmlEl("p", { className: "a6-note" });
  const interactionHint = htmlEl("p", {
    className: "a6-note",
    text: "Drag the stage to orbit · wheel or Zoom to zoom · click the stage to cast a camera ray · Step walks the BSP order or advances the particle field (see Step target).",
  });

  let ticker: Ticker | null = createTicker(() => tick(), BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  let stage: StageHandle;
  let presetSelect: HTMLSelectElement;
  let zoomInput: HTMLInputElement;
  let cullButton: HTMLButtonElement;
  let cullScaleInput: HTMLInputElement;
  let acceleratorSelect: HTMLSelectElement;
  let stepModeSelect: HTMLSelectElement;
  let particleSelect: HTMLSelectElement;
  let neighborInput: HTMLInputElement;
  let drag: { pointerId: number; x: number; y: number; moved: boolean; yaw: number; pitch: number } | null =
    null;

  /* ----------------------------- helpers ------------------------------- */

  function run(label: string, action: () => void): void {
    try {
      action();
    } catch (error) {
      const text = `${label} failed — ${errorMessage(error)}`;
      wb.log.append(text, "bad");
      showMessage(text, "bad");
    }
  }

  function showMessage(text: string, tone: Tone = "muted"): void {
    messageEl.textContent = text;
    messageEl.className = `wb-msg wb-tone-${tone}`;
    messageEl.hidden = text.length === 0;
  }

  function currentCamera(): Camera {
    return makeCamera(state.cam);
  }

  function cullCamera(): Camera {
    return cullCameraFor(state.cam, state.cullScale);
  }

  /* ----------------------------- controls ------------------------------ */

  const scenarioBar = createToolbar({ ariaLabel: "Scenario, camera and culling" });
  wb.tools.append(scenarioBar.element);
  presetSelect = scenarioBar.select(
    "Scenario",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    state.preset.id,
    (value) => run("Load scenario", () => loadPreset(value)),
  );
  zoomInput = scenarioBar.range("Zoom", {
    min: 4,
    max: 40,
    step: 0.5,
    value: state.cam.radius,
    format: (value) => `r ${value.toFixed(1)}`,
    onInput: (value) =>
      run("Zoom", () => {
        state.cam.radius = clamp(value, 4, 40);
        paintScene();
      }),
  });
  zoomInput.addEventListener("change", () =>
    run("Zoom", () => {
      wb.log.append(
        `view zoom → radius ${state.cam.radius.toFixed(1)} around (${fmtVec(state.cam.target)})`,
        "muted",
      );
    }),
  );
  scenarioBar.button(
    "Reset view",
    () =>
      run("Reset view", () => {
        state.cam = cloneCam(state.preset.camera);
        zoomInput.value = String(state.cam.radius);
        wb.log.append(
          `view reset → radius ${state.cam.radius.toFixed(1)} · yaw ${state.cam.yaw.toFixed(2)} · pitch ${state.cam.pitch.toFixed(2)}`,
          "muted",
        );
        showMessage("View reset to the scenario camera.", "muted");
        paint();
      }),
    { title: "Restore the scenario's default orbit position and zoom" },
  );
  cullButton = scenarioBar.button("Cull frustum: off", () => run("Cull", toggleCull), {
    title: "Toggle solver.cull() and highlight visible versus culled leaves",
  });
  cullScaleInput = scenarioBar.range("Cull FOV scale", {
    min: 0.3,
    max: 1,
    step: 0.05,
    value: state.cullScale,
    format: (value) => `×${value.toFixed(2)}`,
    onInput: (value) =>
      run("Cull FOV", () => {
        state.cullScale = clamp(value, 0.3, 1);
        paintScene();
      }),
  });
  cullScaleInput.addEventListener("change", () =>
    run("Cull FOV", () => {
      wb.log.append(
        `cull camera FOV scale → ×${state.cullScale.toFixed(2)} (view FOV ${((state.cam.fovY * 180) / Math.PI).toFixed(0)}°)`,
        "muted",
      );
    }),
  );

  const renderBar = createToolbar({ ariaLabel: "Accelerator, BSP and rays" });
  wb.tools.append(renderBar.element);
  acceleratorSelect = renderBar.select(
    "Accelerator target",
    [
      { label: "BVH", value: "bvh" },
      { label: "kd-tree", value: "kd" },
      { label: "brute force", value: "brute" },
    ],
    state.accelerator,
    (value) =>
      run("Accelerator", () => {
        const next: GraphicsAccelerator = value === "kd" || value === "brute" ? value : "bvh";
        state.accelerator = next;
        wb.log.append(`accelerator target → ${next} (press Build accelerator to rebuild)`, "muted");
        showMessage(`Accelerator target set to ${next}. Press “Build accelerator” to call buildAccelerator().`, "muted");
      }),
  );
  renderBar.button("Build accelerator", () => run("Build accelerator", buildAccelerator), {
    title: "Call solver.buildAccelerator({accelerator}) and report the real tracer fields",
  });
  renderBar.button("Refit accelerator", () => run("Refit accelerator", refitAccelerator), {
    title: "Call solver.refitAccelerator(); BVHs keep topology when the triangle count is unchanged",
  });
  renderBar.button("Build BSP", () => run("Build BSP", buildBsp), {
    title: "Call solver.buildBSP() and prepare the painter-order walk",
  });
  renderBar.button("Cast centre ray", () => run("Cast centre ray", castCentreRay), {
    title: "Cast a camera ray through the middle of the stage",
  });
  renderBar.button("Clear ray", () => run("Clear ray", clearRay), {
    title: "Remove the current ray and hit highlight",
  });

  const stepBar = createToolbar({ ariaLabel: "Transport target and particle query" });
  wb.tools.append(stepBar.element);
  stepModeSelect = stepBar.select(
    "Step target",
    [
      { label: "BSP visibility order", value: "bsp" },
      { label: "Particle field", value: "particles" },
    ],
    state.stepMode,
    (value) => run("Step target", () => setStepMode(value === "particles" ? "particles" : "bsp")),
  );
  particleSelect = stepBar.select(
    "Selected particle",
    [{ label: "—", value: "" }],
    state.selectedParticleId ?? "",
    (value) => run("Select particle", () => selectParticle(value)),
  );
  neighborInput = stepBar.range("Neighbour radius", {
    min: 0.2,
    max: 3,
    step: 0.05,
    value: state.neighborRadius,
    format: (value) => value.toFixed(2),
    onInput: (value) =>
      run("Neighbour radius", () => {
        state.neighborRadius = clamp(value, 0.2, 3);
        paintScene();
      }),
  });
  neighborInput.addEventListener("change", () =>
    run("Neighbour radius", () => {
      wb.log.append(
        `neighbour query radius → ${state.neighborRadius.toFixed(2)} (particleNeighbors / particlesWithin)`,
        "muted",
      );
    }),
  );

  const meshBar = createToolbar({ ariaLabel: "Mesh operations" });
  wb.tools.append(meshBar.element);
  meshBar.button("Subdivide selected", () => run("Subdivide", subdivideSelected), {
    primary: true,
    title: "Call solver.subdivideMesh() on the selected node's mesh (Loop subdivision)",
  });
  meshBar.button("Decimate selected", () => run("Decimate", decimateSelected), {
    title: "Call solver.decimateMesh() on the selected node's mesh (quadric edge collapse)",
  });

  wb.tools.append(scenarioNote, interactionHint, messageEl);

  /* ------------------------------- stage ------------------------------- */

  stage = createStage(wb.stageHost, {
    width: STAGE_W,
    height: STAGE_H,
    padding: 0,
    grid: false,
    minWidth: STAGE_MIN_WIDTH,
    ariaLabel:
      "3-D scene projected from solver world triangles, with cull frustum boundary, BSP walk, ray and particles",
  });
  wb.addCleanup(() => stage.dispose());

  /* ---------------------------- stage events --------------------------- */

  function svgPoint(clientX: number, clientY: number): { x: number; y: number } | null {
    try {
      const ctm = stage.svg.getScreenCTM();
      if (ctm !== null) {
        const point = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
        return { x: point.x, y: point.y };
      }
    } catch {
      // fall through to the rectangle-based mapping
    }
    const rect = stage.svg.getBoundingClientRect();
    if (!(rect.width > 0) || !(rect.height > 0)) return null;
    const scale = Math.min(rect.width / STAGE_W, rect.height / STAGE_H);
    if (!(scale > 0)) return null;
    const offsetX = (rect.width - STAGE_W * scale) / 2;
    const offsetY = (rect.height - STAGE_H * scale) / 2;
    return {
      x: (clientX - rect.left - offsetX) / scale,
      y: (clientY - rect.top - offsetY) / scale,
    };
  }

  const onPointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    if (!svgPoint(event.clientX, event.clientY)) return;
    drag = {
      pointerId: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      moved: false,
      yaw: state.cam.yaw,
      pitch: state.cam.pitch,
    };
    try {
      stage.svg.setPointerCapture(event.pointerId);
    } catch {
      // pointer capture is best-effort
    }
    event.preventDefault();
  };

  const onPointerMove = (event: PointerEvent): void => {
    if (drag === null || event.pointerId !== drag.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    run("Orbit", () => {
      state.cam.yaw = drag ? drag.yaw - dx * 0.008 : state.cam.yaw;
      state.cam.pitch = clamp((drag ? drag.pitch : state.cam.pitch) + dy * 0.006, -1.2, 1.2);
      paintScene();
    });
  };

  const onPointerUp = (event: PointerEvent): void => {
    if (drag === null || event.pointerId !== drag.pointerId) return;
    const finished = drag;
    drag = null;
    try {
      stage.svg.releasePointerCapture(event.pointerId);
    } catch {
      // ignore
    }
    if (finished.moved) {
      wb.log.append(
        `orbit → yaw ${state.cam.yaw.toFixed(2)} rad · pitch ${state.cam.pitch.toFixed(2)} rad · radius ${state.cam.radius.toFixed(1)}`,
        "muted",
      );
    } else {
      const point = svgPoint(event.clientX, event.clientY);
      if (point) run("Cast ray", () => castRayAt(point.x, point.y));
    }
    event.preventDefault();
  };

  const onPointerCancel = (event: PointerEvent): void => {
    if (drag !== null && event.pointerId === drag.pointerId) drag = null;
  };

  const onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    run("Zoom", () => {
      const factor = event.deltaY > 0 ? 1.08 : 1 / 1.08;
      state.cam.radius = clamp(state.cam.radius * factor, 4, 40);
      zoomInput.value = String(state.cam.radius);
      paintScene();
    });
  };

  stage.svg.addEventListener("pointerdown", onPointerDown as EventListener);
  window.addEventListener("pointermove", onPointerMove as EventListener);
  window.addEventListener("pointerup", onPointerUp as EventListener);
  window.addEventListener("pointercancel", onPointerCancel as EventListener);
  stage.svg.addEventListener("wheel", onWheel as EventListener, { passive: false });
  wb.addCleanup(() => {
    stage.svg.removeEventListener("pointerdown", onPointerDown as EventListener);
    window.removeEventListener("pointermove", onPointerMove as EventListener);
    window.removeEventListener("pointerup", onPointerUp as EventListener);
    window.removeEventListener("pointercancel", onPointerCancel as EventListener);
    stage.svg.removeEventListener("wheel", onWheel as EventListener);
  });

  wb.inspector.tableHost.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const row = target.closest<HTMLTableRowElement>("tr.wb-table-row");
    if (row === null || !wb.inspector.tableHost.contains(row)) return;
    const id = row.dataset.rowId;
    if (id) run("Select node", () => selectNode(id));
  });

  /* --------------------------- scenario install ------------------------ */

  function updateCullButton(): void {
    cullButton.textContent = state.cullEnabled ? "Cull frustum: on" : "Cull frustum: off";
    cullButton.classList.toggle("wb-btn-primary", state.cullEnabled);
    cullButton.setAttribute("aria-pressed", state.cullEnabled ? "true" : "false");
  }

  function updateParticleSelect(): void {
    const particles = state.solver.particles.toArray();
    const ids = particles.map((particle) => particle.id);
    if (ids.length === 0) {
      state.selectedParticleId = null;
      particleSelect.replaceChildren(htmlEl("option", { text: "none", attrs: { value: "" } }));
      particleSelect.value = "";
      particleSelect.disabled = true;
      return;
    }
    if (state.selectedParticleId === null || !ids.includes(state.selectedParticleId)) {
      state.selectedParticleId = ids[0];
    }
    particleSelect.replaceChildren(
      ...ids.map((id) => htmlEl("option", { text: id, attrs: { value: id } })),
    );
    particleSelect.disabled = false;
    particleSelect.value = state.selectedParticleId;
  }

  function syncTransportLabel(): void {
    transport.setLabel(
      state.stepMode === "bsp"
        ? "BSP visibility walk · solver.bspOrder (back-to-front)"
        : `Particle field · solver.stepParticles(${PARTICLE_DT})`,
    );
  }

  function loadPreset(id: string): void {
    const preset = PRESETS.find((entry) => entry.id === id) ?? PRESETS[0];
    stopPlayback();
    const built = buildPresetSolver(preset);
    state.solver = built.solver;
    state.preset = preset;
    state.cam = cloneCam(preset.camera);
    state.cullEnabled = false;
    state.cullScale = CULL_SCALE_DEFAULT;
    state.stepMode = preset.particle ? "particles" : "bsp";
    state.accelerator = built.solver.getRayTracerOptions().accelerator ?? "bvh";
    state.bspOrder = null;
    state.bspStep = 0;
    state.particleSteps = 0;
    state.ray = null;
    state.particleInputs = built.meta.particleInputs;
    state.selectedNodeId = built.meta.selectedNodeId;
    state.selectedParticleId = built.meta.selectedParticleId;

    built.solver.buildAccelerator({ accelerator: state.accelerator });
    const tracer = built.solver.rayTracer;

    presetSelect.value = preset.id;
    zoomInput.value = String(state.cam.radius);
    cullScaleInput.value = String(state.cullScale);
    acceleratorSelect.value = state.accelerator;
    stepModeSelect.value = state.stepMode;
    updateCullButton();
    updateParticleSelect();
    syncTransportLabel();
    transport.setPlaying(false);
    transport.setStatus("ready", "muted");
    scenarioNote.textContent = preset.description;
    showMessage(
      preset.particle
        ? "Particle scenario: pick a particle, then Step advances solver.stepParticles()."
        : "Drag to orbit, wheel to zoom, click the stage to cast a ray.",
      "muted",
    );

    wb.log.append(`loaded scenario “${preset.label}”`, "accent");
    wb.log.append(
      `built accelerator ${tracer.accelerator} / ${tracer.buildMethod} · ${tracer.triangleCount} triangles · ${built.solver.nodes().length} nodes · ${built.solver.worldTriangles().length} world triangles`,
      "muted",
    );
    paint();
  }

  function resetView(): void {
    state.cam = cloneCam(state.preset.camera);
    zoomInput.value = String(state.cam.radius);
    wb.log.append("view reset", "muted");
    paint();
  }

  /* ------------------------------- frame ------------------------------- */

  function effectiveLeaves(): number {
    const nodes = state.solver.nodes();
    const byId = new Map(nodes.map((node) => [node.id, node] as const));
    let count = 0;
    for (const node of nodes) {
      if (node.kind === "group" || node.meshId === undefined) continue;
      let current: SceneNode | undefined = node;
      let visible = true;
      while (current) {
        if (!current.visible) {
          visible = false;
          break;
        }
        if (current.parentId === null || current.parentId === ROOT_ID) break;
        current = byId.get(current.parentId);
      }
      if (visible) count += 1;
    }
    return count;
  }

  function queryNeighborhood(): Neighborhood {
    const particles = state.solver.particles;
    const id = state.selectedParticleId;
    const selected = id === null ? undefined : particles.get(id);
    if (selected === undefined) {
      return { selected: null, neighbors: [], neighborIds: new Set<string>(), within: 0 };
    }
    try {
      const neighbors = state.solver.particleNeighbors(selected.id, state.neighborRadius);
      const within = state.solver.particlesWithin(selected.position, state.neighborRadius);
      return {
        selected,
        neighbors,
        neighborIds: new Set(neighbors.map((neighbor) => neighbor.particle.id)),
        within: within.length,
      };
    } catch {
      return { selected, neighbors: [], neighborIds: new Set<string>(), within: 0 };
    }
  }

  function computeFrame(): Frame {
    const solver = state.solver;
    const camera = currentCamera();
    const basis = basisFor(camera);
    const triangles = solver.worldTriangles();
    const totalLeaves = effectiveLeaves();
    let visibleNodes: Set<string> | null = null;
    let visibleLeaves = 0;
    if (state.cullEnabled) {
      const items: RenderItem[] = solver.cull(cullCamera());
      visibleNodes = new Set(items.map((item) => item.nodeId));
      visibleLeaves = items.length;
    }
    const bspActive =
      state.stepMode === "bsp" && state.bspOrder !== null && state.bspStep > 0;
    const bsp =
      bspActive && state.bspOrder !== null
        ? { order: state.bspOrder.order, step: state.bspStep }
        : null;
    let drawn: number;
    if (bsp !== null) {
      drawn = Math.min(bsp.step, bsp.order.length);
    } else if (visibleNodes !== null) {
      drawn = triangles.reduce(
        (count, triangle) => count + (visibleNodes?.has(triangle.nodeId) ? 1 : 0),
        0,
      );
    } else {
      drawn = triangles.length;
    }
    return {
      camera,
      basis,
      triangles,
      visibleNodes,
      visibleLeaves,
      totalLeaves,
      drawn,
      bsp,
      neighborhood: queryNeighborhood(),
      ray: state.ray,
    };
  }

  /* ------------------------------ drawing ------------------------------ */

  function materialColorFor(triangle: WorldTriangle, cache: Map<string, Vec3>): Vec3 {
    let color = cache.get(triangle.materialId);
    if (color === undefined) {
      color = state.solver.material(triangle.materialId)?.color ?? FALLBACK_COLOR;
      cache.set(triangle.materialId, color);
    }
    return color;
  }

  function drawGround(layer: SVGGElement, basis: Basis): void {
    const extent = 12;
    for (let index = -extent; index <= extent; index += 2) {
      const strong = index === 0;
      const zSeg = projectSegment([index, 0, -extent], [index, 0, extent], basis);
      if (zSeg) lineEl(layer, zSeg, strong ? theme.line : theme.grid, strong ? 1.1 : 0.8, strong ? 0.85 : 0.55);
      const xSeg = projectSegment([-extent, 0, index], [extent, 0, index], basis);
      if (xSeg) lineEl(layer, xSeg, strong ? theme.line : theme.grid, strong ? 1.1 : 0.8, strong ? 0.85 : 0.55);
    }
  }

  function drawFrustumBoundary(layer: SVGGElement, frame: Frame): void {
    const camera = cullCamera();
    const resolved = resolveCamera(camera);
    const tanY = Math.tan(resolved.fovY / 2);
    const tanX = tanY * resolved.aspect;
    const depth = resolved.far;
    const center = addVec3(resolved.position, scaleVec3(resolved.forward, depth));
    const signs: readonly (readonly [number, number])[] = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ];
    const corners: Vec3[] = signs.map(([sx, sy]) =>
      addVec3(
        addVec3(center, scaleVec3(resolved.right, sx * tanX * depth)),
        scaleVec3(resolved.up, sy * tanY * depth),
      ),
    );
    for (let index = 0; index < corners.length; index += 1) {
      const segment = projectSegment(corners[index], corners[(index + 1) % corners.length], frame.basis);
      if (segment) lineEl(layer, segment, theme.accentLine, 1, 0.65, "6 5");
    }
    const topLeft = projectPoint(corners[3], frame.basis);
    if (
      topLeft !== null &&
      topLeft.x >= 0 &&
      topLeft.x <= STAGE_W &&
      topLeft.y >= 0 &&
      topLeft.y <= STAGE_H
    ) {
      layer.append(
        svgEl(
          "text",
          {
            x: round1(topLeft.x + 5),
            y: round1(topLeft.y + 13),
            fill: theme.muted,
            "font-family": theme.mono,
            "font-size": 10,
          },
          [`cull frustum FOV ×${state.cullScale.toFixed(2)}`],
        ),
      );
    }
  }

  function drawScene(layer: SVGGElement, frame: Frame, colors: Map<string, Vec3>): void {
    const projected: ProjectedTriangle[] = [];
    for (const triangle of frame.triangles) {
      const item = projectTriangle(triangle, frame.basis);
      if (item !== null) projected.push(item);
    }
    projected.sort((a, b) => b.depth - a.depth);
    for (const item of projected) {
      const culled =
        frame.visibleNodes !== null && !frame.visibleNodes.has(item.triangle.nodeId);
      if (culled) {
        layer.append(
          polygonEl(item.points, {
            fill: "rgba(147, 161, 177, 0.11)",
            stroke: "rgba(147, 161, 177, 0.45)",
            "stroke-width": 0.8,
            "stroke-dasharray": "3 3",
            "stroke-linejoin": "round",
          }),
        );
        continue;
      }
      const selected = state.selectedNodeId === item.triangle.nodeId;
      layer.append(
        polygonEl(item.points, {
          fill: shade(materialColorFor(item.triangle, colors), item.triangle.normal),
          stroke: selected ? theme.accent : "rgba(5, 10, 16, 0.55)",
          "stroke-width": selected ? 1.4 : 0.55,
          "stroke-linejoin": "round",
        }),
      );
    }
  }

  function drawBsp(
    layer: SVGGElement,
    overlay: SVGGElement,
    frame: Frame,
    colors: Map<string, Vec3>,
  ): void {
    const bsp = frame.bsp;
    if (bsp === null) return;
    for (let index = 0; index < bsp.order.length; index += 1) {
      const triangle = bsp.order[index];
      const projected = projectTriangle(triangle, frame.basis);
      if (projected === null) continue;
      const current = index === bsp.step - 1;
      const alreadyDrawn = index < bsp.step - 1;
      layer.append(
        polygonEl(projected.points, {
          fill: shade(materialColorFor(triangle, colors), triangle.normal),
          opacity: current ? 1 : alreadyDrawn ? 0.4 : 0.07,
          stroke: current ? theme.hot : "rgba(5, 10, 16, 0.4)",
          "stroke-width": current ? 2 : 0.4,
          "stroke-linejoin": "round",
        }),
      );
      if (current) {
        let cx = 0;
        let cy = 0;
        for (const point of projected.points) {
          cx += point[0];
          cy += point[1];
        }
        cx /= projected.points.length;
        cy /= projected.points.length;
        addLabel(
          overlay,
          cx,
          cy - 6,
          `BSP ${index + 1}/${bsp.order.length} · ${triangle.nodeId} · tri #${triangle.index}`,
          theme.hot,
        );
      }
    }
  }

  function drawSelectedNodeLabel(overlay: SVGGElement, frame: Frame): void {
    if (state.selectedNodeId === null) return;
    try {
      const bounds = state.solver.worldBounds(state.selectedNodeId);
      const center = aabbCenter(bounds);
      // Label above the node's AABB rather than on it, so hit labels stay readable.
      const above: Vec3 = [center[0], bounds.max[1] + 0.12, center[2]];
      const labelPoint = projectPoint(above, frame.basis);
      if (labelPoint !== null) {
        addLabel(overlay, labelPoint.x, labelPoint.y - 4, `selected: ${state.selectedNodeId}`, theme.accent);
      }
    } catch {
      // A node can disappear between a selection and a redraw; nothing to label then.
    }
  }

  function drawRay(layer: SVGGElement, overlay: SVGGElement, frame: Frame): void {
    const current = frame.ray;
    if (current === null) return;
    const { ray, hit } = current;
    const end: Vec3 = hit
      ? hit.point
      : [
          ray.origin[0] + ray.direction[0] * 60,
          ray.origin[1] + ray.direction[1] * 60,
          ray.origin[2] + ray.direction[2] * 60,
        ];
    const segment = projectSegment(ray.origin, end, frame.basis);
    if (segment !== null) {
      lineEl(layer, segment, theme.accent, 1.4, 0.9, "6 4");
    }
    if (hit) {
      const projected = projectTriangle(hit.triangle, frame.basis);
      if (projected !== null) {
        layer.append(
          polygonEl(projected.points, {
            fill: "rgba(255, 118, 118, 0.24)",
            stroke: theme.bad,
            "stroke-width": 2,
            "stroke-linejoin": "round",
          }),
        );
      }
      const point = projectPoint(hit.point, frame.basis);
      if (point !== null) {
        layer.append(
          svgEl("circle", {
            cx: round1(point.x),
            cy: round1(point.y),
            r: 4.5,
            fill: theme.hot,
            stroke: "#0a1119",
            "stroke-width": 1.5,
          }),
        );
        addLabel(
          overlay,
          point.x + 12,
          point.y - 10,
          `hit ${hit.nodeId} · t=${hit.t.toFixed(2)}`,
          theme.hot,
        );
      }
    } else {
      const point = projectPoint(end, frame.basis);
      if (point !== null) {
        layer.append(
          svgEl("circle", {
            cx: round1(point.x),
            cy: round1(point.y),
            r: 4,
            fill: "none",
            stroke: theme.muted,
            "stroke-width": 1.4,
            "stroke-dasharray": "2 2",
          }),
        );
        addLabel(overlay, point.x, point.y - 9, "ray miss", theme.muted);
      }
    }
  }

  function drawParticles(layer: SVGGElement, overlay: SVGGElement, frame: Frame): void {
    const { selected, neighbors, neighborIds } = frame.neighborhood;
    const selectedPoint = selected === null ? null : projectPoint(selected.position, frame.basis);
    if (selected !== null && selectedPoint !== null) {
      const radiusPx = clamp(
        (state.neighborRadius * (STAGE_H / 2)) / (frame.basis.tanY * selectedPoint.z),
        0,
        STAGE_H * 4,
      );
      layer.append(
        svgEl("circle", {
          cx: round1(selectedPoint.x),
          cy: round1(selectedPoint.y),
          r: round1(radiusPx),
          fill: "none",
          stroke: theme.accent,
          "stroke-width": 1.2,
          "stroke-dasharray": "5 4",
          opacity: 0.75,
        }),
      );
      for (const neighbor of neighbors) {
        const point = projectPoint(neighbor.particle.position, frame.basis);
        if (point === null) continue;
        layer.append(
          svgEl("line", {
            x1: round1(selectedPoint.x),
            y1: round1(selectedPoint.y),
            x2: round1(point.x),
            y2: round1(point.y),
            stroke: theme.good,
            "stroke-width": 1,
            opacity: 0.4,
          }),
        );
      }
    }
    for (const particle of state.solver.particles.toArray()) {
      const point = projectPoint(particle.position, frame.basis);
      if (point === null) continue;
      const radiusPx = clamp(
        (particle.radius * (STAGE_H / 2)) / (frame.basis.tanY * point.z),
        1.6,
        12,
      );
      const isSelected = selected !== null && selected.id === particle.id;
      const isNeighbor = neighborIds.has(particle.id);
      layer.append(
        svgEl("circle", {
          cx: round1(point.x),
          cy: round1(point.y),
          r: round1(radiusPx),
          fill: isSelected ? theme.hot : isNeighbor ? theme.good : "rgba(122, 215, 209, 0.85)",
          stroke: "#08111a",
          "stroke-width": 0.8,
        }),
      );
    }
    if (selected !== null && selectedPoint !== null) {
      addLabel(
        overlay,
        selectedPoint.x,
        selectedPoint.y - 13,
        `${selected.id} · r=${state.neighborRadius.toFixed(2)} · ${neighbors.length} nb`,
        theme.accent,
      );
    }
  }

  function renderStage(frame: Frame): void {
    stage.clear();
    const gridLayer = stage.layer("grid");
    const frustumLayer = stage.layer("frustum");
    const sceneLayer = stage.layer("scene");
    const rayLayer = stage.layer("ray");
    const particleLayer = stage.layer("particles");
    const overlayLayer = stage.layer("overlay");
    const colors = new Map<string, Vec3>();

    drawGround(gridLayer, frame.basis);
    drawFrustumBoundary(frustumLayer, frame);
    if (frame.bsp !== null) {
      drawBsp(sceneLayer, overlayLayer, frame, colors);
    } else {
      drawScene(sceneLayer, frame, colors);
      drawSelectedNodeLabel(overlayLayer, frame);
    }
    drawRay(rayLayer, overlayLayer, frame);
    drawParticles(particleLayer, overlayLayer, frame);
  }

  /* ------------------------------- stats ------------------------------- */

  function tracerSummary(): string {
    try {
      const tracer = state.solver.rayTracer;
      return `${tracer.accelerator} · ${tracer.buildMethod} · ${tracer.triangleCount} tris${tracer.isCurrent ? "" : " · stale"}`;
    } catch (error) {
      return `error: ${errorMessage(error)}`;
    }
  }

  function selectedSummary(): string {
    const node = state.selectedNodeId === null ? undefined : state.solver.getNode(state.selectedNodeId);
    if (node === undefined) return "none";
    const mesh = node.meshId === undefined ? undefined : state.solver.mesh(node.meshId);
    return mesh === undefined
      ? `${node.id} · ${node.kind}`
      : `${node.id} · ${mesh.id} · ${mesh.vertices.length} v / ${mesh.triangles.length} f`;
  }

  function renderStats(frame: Frame): void {
    const solver = state.solver;
    const nodes = solver.nodes();
    const groups = nodes.filter((node) => node.kind === "group").length;
    const meshes = nodes.filter((node) => node.kind === "mesh").length;
    const instances = nodes.filter((node) => node.kind === "instance").length;
    const bspInfo = solver.bspInfo(false);
    const neighborhood = frame.neighborhood;
    const hit = frame.ray?.hit;
    wb.stats.setRows([
      { key: "Scenario", value: state.preset.label },
      {
        key: "Scene graph",
        value: `${nodes.length} nodes · ${groups} groups · ${meshes} meshes · ${instances} instances`,
      },
      { key: "Registered meshes", value: `${solver.meshes().length}` },
      {
        key: "Triangles",
        value: `${frame.triangles.length} world · ${frame.drawn} drawn`,
      },
      {
        key: "Frustum cull",
        value: state.cullEnabled
          ? `${frame.visibleLeaves} visible · ${Math.max(0, frame.totalLeaves - frame.visibleLeaves)} culled of ${frame.totalLeaves} leaves`
          : `off · ${frame.totalLeaves} leaves`,
        tone: state.cullEnabled ? "accent" : "muted",
      },
      {
        key: "BSP tree",
        value:
          bspInfo === null
            ? "not built"
            : `${bspInfo.size} nodes · height ${bspInfo.height} · ${bspInfo.splitCount} splits`,
      },
      {
        key: "BSP order",
        value:
          state.bspOrder === null
            ? "not computed"
            : `${state.bspOrder.order.length} triangles · step ${state.bspStep}`,
      },
      {
        key: "Ray",
        value:
          frame.ray === null
            ? "no ray cast"
            : hit !== undefined
              ? `hit ${hit.nodeId} · t=${hit.t.toFixed(3)}`
              : "miss — no triangle",
        tone: frame.ray === null ? "muted" : hit !== undefined ? "good" : "hot",
      },
      {
        key: "Particles",
        value: `${solver.particles.size} · tick ${state.particleSteps} / ${MAX_PARTICLE_STEPS}`,
      },
      {
        key: "Neighbours",
        value:
          neighborhood.selected === null
            ? "no particle selected"
            : `${neighborhood.selected.id}: particleNeighbors=${neighborhood.neighbors.length} · particlesWithin=${neighborhood.within} · r=${state.neighborRadius.toFixed(2)}`,
      },
      { key: "Tracer", value: tracerSummary() },
      { key: "Selected", value: selectedSummary() },
    ]);
  }

  /* ----------------------------- inspector ----------------------------- */

  function renderInspector(): void {
    const solver = state.solver;
    const nodes = solver.nodes();
    const byId = new Map(nodes.map((node) => [node.id, node] as const));
    const childCounts = new Map<string, number>();
    for (const node of nodes) {
      if (node.parentId !== null) {
        childCounts.set(node.parentId, (childCounts.get(node.parentId) ?? 0) + 1);
      }
    }
    const rows: InspectorTableRow[] = nodes.map((node) => {
      let depth = 0;
      let parentId = node.parentId;
      let guard = 0;
      while (parentId !== null && parentId !== ROOT_ID && guard < 64) {
        depth += 1;
        parentId = byId.get(parentId)?.parentId ?? null;
        guard += 1;
      }
      return {
        id: node.id,
        cells: [
          `${"· ".repeat(depth)}${node.name ?? node.id}`,
          node.kind,
          String(childCounts.get(node.id) ?? 0),
          node.visible ? "yes" : "no",
          node.materialId,
        ],
        tone: node.visible ? "muted" : "bad",
        highlight: node.id === state.selectedNodeId,
      };
    });
    wb.inspector.setTable(
      ["Node", "Kind", "Children", "Visible", "Material"],
      rows,
      "Empty scene.",
    );
  }

  function updateStageAside(frame: Frame): void {
    const bits: string[] = [state.preset.label];
    if (state.cullEnabled) bits.push(`cull ${frame.visibleLeaves}/${frame.totalLeaves}`);
    if (frame.bsp !== null) bits.push(`BSP ${frame.bsp.step}/${frame.bsp.order.length}`);
    if (frame.ray !== null) bits.push(frame.ray.hit !== undefined ? "ray hit" : "ray miss");
    wb.setStageAside(bits.join(" · "));
  }

  function updateTransportCounts(): void {
    if (state.stepMode === "bsp") {
      const total = state.bspOrder?.order.length ?? 0;
      transport.setStepCount(state.bspStep, total);
    } else {
      transport.setStepCount(state.particleSteps, MAX_PARTICLE_STEPS);
    }
  }

  function paintScene(): void {
    const frame = computeFrame();
    renderStage(frame);
    renderStats(frame);
    updateStageAside(frame);
    updateTransportCounts();
  }

  function paint(): void {
    paintScene();
    renderInspector();
  }

  /* --------------------------- solver actions -------------------------- */

  function setSpeed(speed: number): void {
    state.speed = speed;
    const interval = Math.max(80, BASE_TICK_MS / Math.max(0.1, speed));
    ticker?.setInterval(interval);
    wb.log.append(`transport speed → ${speed}× (tick every ${Math.round(interval)} ms)`, "muted");
  }

  function stopPlayback(): void {
    ticker?.stop();
    transport.setPlaying(false);
  }

  function requestPause(): void {
    stopPlayback();
    transport.setStatus("paused", "muted");
    wb.log.append("paused the transport (no further solver steps)", "muted");
  }

  function ensureBspOrder(): State["bspOrder"] {
    const viewer = currentCamera().position;
    const version = state.solver.scene.version;
    const cached = state.bspOrder;
    if (cached !== null && cached.version === version && sameVec(cached.viewer, viewer)) {
      return cached;
    }
    const wasBuilt = state.solver.bspInfo(false) !== null;
    let order: WorldTriangle[];
    try {
      order = state.solver.bspOrder(viewer, "back-to-front");
    } catch (error) {
      wb.log.append(`bspOrder() failed — ${errorMessage(error)}`, "bad");
      return null;
    }
    const cache = { order, viewer, version: state.solver.scene.version };
    state.bspOrder = cache;
    state.bspStep = 0;
    if (wasBuilt) {
      wb.log.append(
        `bspOrder() recomputed for the moved viewer / edited scene → ${order.length} triangles · walk restarted`,
        "muted",
      );
    } else {
      const info = state.solver.bspInfo(false);
      wb.log.append(
        `BSP built lazily by bspOrder() → ${info?.size ?? 0} nodes · height ${info?.height ?? 0} · ${info?.splitCount ?? 0} splits · order ${order.length} triangles`,
        "muted",
      );
    }
    return cache;
  }

  function buildBsp(): void {
    state.solver.buildBSP();
    const info = state.solver.bspInfo(false);
    try {
      const order = state.solver.bspOrder(currentCamera().position, "back-to-front");
      state.bspOrder = {
        order,
        viewer: currentCamera().position,
        version: state.solver.scene.version,
      };
      state.bspStep = 0;
      wb.log.append(
        `buildBSP() → ${info?.size ?? 0} BSP nodes · height ${info?.height ?? 0} · ${info?.splitCount ?? 0} split fragments · bspOrder(back-to-front) = ${order.length} triangles`,
        "good",
      );
      showMessage(
        `BSP built: ${info?.size ?? 0} nodes, height ${info?.height ?? 0}, ${info?.splitCount ?? 0} splits. Step target “BSP visibility order” walks the ${order.length}-triangle order.`,
        "accent",
      );
    } catch (error) {
      wb.log.append(`bspOrder() after buildBSP() failed — ${errorMessage(error)}`, "bad");
      throw error;
    }
    paint();
  }

  function buildAccelerator(): void {
    state.solver.buildAccelerator({ accelerator: state.accelerator });
    const tracer = state.solver.rayTracer;
    wb.log.append(
      `buildAccelerator({ accelerator: '${tracer.accelerator}' }) → ${tracer.buildMethod} build · ${tracer.triangleCount} triangles · leafSize ${tracer.leafSize} · kdLeafSize ${tracer.kdLeafSize} · current=${tracer.isCurrent}`,
      "good",
    );
    showMessage(
      `Accelerator rebuilt: ${tracer.accelerator} / ${tracer.buildMethod} over ${tracer.triangleCount} triangles. The tracer exposes no per-query traversal counters.`,
      "accent",
    );
    paint();
  }

  function refitAccelerator(): void {
    state.solver.refitAccelerator();
    const tracer = state.solver.rayTracer;
    wb.log.append(
      `refitAccelerator() → ${tracer.accelerator} · ${tracer.triangleCount} triangles · current=${tracer.isCurrent} (BVH keeps topology when the triangle count is unchanged; kd-tree and brute rebuild)`,
      "good",
    );
    showMessage(
      `Accelerator refitted: ${tracer.accelerator}, ${tracer.triangleCount} triangles${tracer.isCurrent ? "" : " (stale)"}.`,
      "accent",
    );
    paint();
  }

  function toggleCull(): void {
    state.cullEnabled = !state.cullEnabled;
    updateCullButton();
    wb.log.append(
      `frustum culling ${state.cullEnabled ? "on" : "off"} · solver.cull(camera with FOV ×${state.cullScale.toFixed(2)})`,
      "accent",
    );
    showMessage(
      state.cullEnabled
        ? "Culling on: leaves outside the narrower cull frustum are real solver.cull() rejects and are drawn faint with dashed edges."
        : "Culling off: every visible leaf from solver.worldTriangles() is drawn; the dashed outline still shows where the cull frustum would be.",
      "muted",
    );
    paint();
  }

  function invalidateSceneDerived(): void {
    state.bspOrder = null;
    state.bspStep = 0;
    state.ray = null;
  }

  function selectedMeshTarget(): { node: SceneNode; meshId: string } | null {
    const node =
      state.selectedNodeId === null ? undefined : state.solver.getNode(state.selectedNodeId);
    if (node === undefined || node.meshId === undefined) return null;
    if (state.solver.mesh(node.meshId) === undefined) return null;
    return { node, meshId: node.meshId };
  }

  function subdivideSelected(): void {
    const target = selectedMeshTarget();
    if (target === null) {
      wb.log.append("subdivideMesh skipped — select a mesh or instance node first", "muted");
      showMessage("Select a mesh or instance node in the scene graph first.", "muted");
      return;
    }
    const mesh = state.solver.mesh(target.meshId);
    if (mesh === undefined) return;
    const before = mesh.triangles.length;
    const beforeVertices = mesh.vertices.length;
    if (before === 0 || before * 4 > MAX_MESH_TRIANGLES) {
      const text = `subdivideMesh skipped — ${before} × 4 would exceed the ${MAX_MESH_TRIANGLES}-triangle drawing limit`;
      wb.log.append(text, "hot");
      showMessage(text, "hot");
      return;
    }
    const edited = state.solver.subdivideMesh(target.meshId);
    const after = state.solver.mesh(target.meshId);
    invalidateSceneDerived();
    wb.log.append(
      `subdivideMesh('${target.meshId}') → Loop subdivision: ${beforeVertices} → ${edited.vertexCount} vertices · ${before} → ${edited.triangleCount} triangles · registered mesh now ${after?.vertices.length ?? 0} v / ${after?.triangles.length ?? 0} f`,
      "good",
    );
    showMessage(
      `Subdivided ${target.meshId}: ${before} → ${edited.triangleCount} triangles, ${beforeVertices} → ${edited.vertexCount} vertices.`,
      "accent",
    );
    paint();
  }

  function decimateSelected(): void {
    const target = selectedMeshTarget();
    if (target === null) {
      wb.log.append("decimateMesh skipped — select a mesh or instance node first", "muted");
      showMessage("Select a mesh or instance node in the scene graph first.", "muted");
      return;
    }
    const mesh = state.solver.mesh(target.meshId);
    if (mesh === undefined) return;
    const before = mesh.triangles.length;
    if (before <= 4) {
      const text = `decimateMesh skipped — ${before} triangles is already minimal for this demo`;
      wb.log.append(text, "hot");
      showMessage(text, "hot");
      return;
    }
    const targetTriangles = Math.max(4, Math.floor(before * 0.7));
    const result = state.solver.decimateMesh(target.meshId, { targetTriangles });
    const after = state.solver.mesh(target.meshId);
    const afterCount = after?.triangles.length ?? result.mesh.triangleCount;
    invalidateSceneDerived();
    wb.log.append(
      `decimateMesh('${target.meshId}', { targetTriangles: ${targetTriangles} }) → ${before} → ${afterCount} triangles · ${result.collapses} collapses · ${result.removedTriangles} removed · maxError ${result.maxError.toFixed(4)}`,
      "good",
    );
    showMessage(
      `Decimated ${target.meshId}: ${before} → ${afterCount} triangles (${result.collapses} edge collapses, max quadric error ${result.maxError.toFixed(3)}).`,
      "accent",
    );
    paint();
  }

  function selectNode(id: string): void {
    const node = state.solver.getNode(id);
    if (node === undefined) return;
    state.selectedNodeId = id;
    const mesh = node.meshId === undefined ? undefined : state.solver.mesh(node.meshId);
    wb.log.append(
      mesh === undefined
        ? `selected node ${id} (${node.kind}) — no mesh attached`
        : `selected node ${id} (${node.kind}) · mesh ${mesh.id} · ${mesh.vertices.length} vertices / ${mesh.triangles.length} triangles`,
      "accent",
    );
    showMessage(
      mesh === undefined
        ? `Selected ${id} (${node.kind}). Mesh operations need a mesh or instance node.`
        : `Selected ${id}: Subdivide/Decimate will edit mesh ${mesh.id}.`,
      "muted",
    );
    paint();
  }

  function selectParticle(id: string): void {
    if (id.length === 0) return;
    const particles = state.solver.particles;
    if (!particles.has(id)) {
      const text = `particle ${id} no longer exists`;
      wb.log.append(text, "bad");
      showMessage(text, "bad");
      return;
    }
    state.selectedParticleId = id;
    let count = 0;
    try {
      count = state.solver.particleNeighbors(id, state.neighborRadius).length;
    } catch (error) {
      wb.log.append(`particleNeighbors() failed — ${errorMessage(error)}`, "bad");
    }
    wb.log.append(
      `selected particle ${id} · particleNeighbors(r=${state.neighborRadius.toFixed(2)}) = ${count}`,
      "accent",
    );
    showMessage(
      `Selected particle ${id}: ${count} neighbours within radius ${state.neighborRadius.toFixed(2)} via the spatial-hash radius query.`,
      "muted",
    );
    paint();
  }

  function setStepMode(mode: State["stepMode"]): void {
    stopPlayback();
    state.stepMode = mode;
    stepModeSelect.value = mode;
    syncTransportLabel();
    transport.setStatus("ready", "muted");
    wb.log.append(
      `transport target → ${mode === "bsp" ? "BSP visibility order (solver.bspOrder)" : "particle field (solver.stepParticles)"}`,
      "accent",
    );
    showMessage(
      mode === "bsp"
        ? "Step/Play walk solver.bspOrder(viewer, back-to-front) one triangle at a time after buildBSP()."
        : `Step/Play call solver.stepParticles(${PARTICLE_DT}) and rebuild the spatial hash; Reset restores the initial particle positions.`,
      "muted",
    );
    paint();
  }

  function castRayAt(x: number, y: number): void {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    if (x < 0 || x > STAGE_W || y < 0 || y > STAGE_H) return;
    const ndcX = clamp((x - STAGE_W / 2) / (STAGE_W / 2), -1, 1);
    const ndcY = -clamp((y - STAGE_H / 2) / (STAGE_H / 2), -1, 1);
    const ray = cameraRay(currentCamera(), ndcX, ndcY);
    const accelerator = state.solver.getRayTracerOptions().accelerator ?? "bvh";
    const hit = state.solver.cast(ray);
    state.ray = hit === undefined ? { ray } : { ray, hit };
    if (hit !== undefined) {
      wb.log.append(
        `cast(ndc ${ndcX.toFixed(3)}, ${ndcY.toFixed(3)}) [${accelerator}] → hit node ${hit.nodeId} · mesh ${hit.meshId} · triangle #${hit.triangleIndex} · t=${hit.t.toFixed(3)} · point (${fmtVec(hit.point)}) · material ${hit.materialId} · frontFace=${hit.frontFace}`,
        "good",
      );
      showMessage(
        `Ray hit ${hit.nodeId} (mesh ${hit.meshId}, triangle #${hit.triangleIndex}) at t=${hit.t.toFixed(3)} · point (${fmtVec(hit.point)}) · frontFace=${hit.frontFace}.`,
        "good",
      );
    } else {
      wb.log.append(
        `cast(ndc ${ndcX.toFixed(3)}, ${ndcY.toFixed(3)}) [${accelerator}] → miss: no triangle on this ray`,
        "hot",
      );
      showMessage(`Ray miss: the ${accelerator} search found no triangle along this ray.`, "muted");
    }
    paint();
  }

  function castCentreRay(): void {
    castRayAt(STAGE_W / 2, STAGE_H / 2);
  }

  function clearRay(): void {
    if (state.ray === null) {
      wb.log.append("clear ray — there was no ray", "muted");
      return;
    }
    state.ray = null;
    wb.log.append("cleared the current ray and hit highlight", "muted");
    showMessage("Ray cleared.", "muted");
    paint();
  }

  /* ---------------------------- transport run -------------------------- */

  function stepBsp(): boolean {
    const cache = ensureBspOrder();
    if (cache === null) return false;
    if (cache.order.length === 0) {
      wb.log.append("BSP order is empty — the visible scene has no triangles", "muted");
      return false;
    }
    if (state.bspStep >= cache.order.length) return false;
    state.bspStep += 1;
    const current = cache.order[state.bspStep - 1];
    wb.log.append(
      `BSP step ${state.bspStep}/${cache.order.length} → triangle #${current.index} on node ${current.nodeId} (mesh ${current.meshId})`,
      "muted",
    );
    showMessage(
      `BSP order ${state.bspStep}/${cache.order.length}: triangle #${current.index} on ${current.nodeId} is the current item; earlier items dim, later items are faint.`,
      "accent",
    );
    paint();
    return state.bspStep < cache.order.length;
  }

  function stepParticles(): boolean {
    if (state.solver.particles.size === 0) {
      wb.log.append("stepParticles skipped — this scenario has no particles", "muted");
      return false;
    }
    if (state.particleSteps >= MAX_PARTICLE_STEPS) return false;
    state.solver.stepParticles(PARTICLE_DT);
    state.particleSteps += 1;
    const selected =
      state.selectedParticleId === null
        ? undefined
        : state.solver.particles.get(state.selectedParticleId);
    wb.log.append(
      `stepParticles(${PARTICLE_DT}) → tick ${state.particleSteps}/${MAX_PARTICLE_STEPS} · ${state.solver.particles.size} particles integrated${selected === undefined ? "" : ` · ${selected.id} at (${fmtVec(selected.position)})`}`,
      "muted",
    );
    showMessage(
      `Particle tick ${state.particleSteps}: solver.stepParticles(${PARTICLE_DT}) moved all ${state.solver.particles.size} particles and rebuilt the spatial hash.`,
      "accent",
    );
    paint();
    return state.particleSteps < MAX_PARTICLE_STEPS;
  }

  function advanceOne(): boolean {
    return state.stepMode === "bsp" ? stepBsp() : stepParticles();
  }

  function tick(): void {
    try {
      const more = advanceOne();
      if (!more) {
        stopPlayback();
        if (state.stepMode === "bsp") {
          const total = state.bspOrder?.order.length ?? 0;
          transport.setStatus(total > 0 ? `walk complete (${total})` : "nothing to walk", "good");
          showMessage(
            total > 0
              ? `BSP walk complete after ${total} triangles. Press Reset to replay.`
              : "The BSP order is empty.",
            "muted",
          );
        } else {
          transport.setStatus("particle run complete", "good");
          showMessage(
            `Particle run reached its ${MAX_PARTICLE_STEPS}-tick limit. Press Reset to restore the initial field.`,
            "muted",
          );
        }
      }
    } catch (error) {
      stopPlayback();
      const text = `transport step failed — ${errorMessage(error)}`;
      wb.log.append(text, "bad");
      showMessage(text, "bad");
      transport.setStatus("error", "bad");
    }
  }

  function requestPlay(): void {
    try {
      if (state.stepMode === "bsp") {
        const cache = ensureBspOrder();
        if (cache === null || cache.order.length === 0) {
          stopPlayback();
          transport.setStatus("nothing to walk", "muted");
          showMessage("The BSP order is empty — nothing to walk.", "muted");
          return;
        }
        if (state.bspStep >= cache.order.length) {
          stopPlayback();
          transport.setStatus("walk complete", "good");
          showMessage("BSP walk is complete. Press Reset to replay it.", "muted");
          return;
        }
      } else {
        if (state.solver.particles.size === 0) {
          stopPlayback();
          transport.setStatus("no particles", "muted");
          showMessage("This scenario has no particles for stepParticles().", "muted");
          return;
        }
        if (state.particleSteps >= MAX_PARTICLE_STEPS) {
          stopPlayback();
          transport.setStatus("run complete", "good");
          showMessage("Particle run is complete. Press Reset to restore the initial field.", "muted");
          return;
        }
      }
      transport.setStatus("playing", "accent");
      ticker?.start();
    } catch (error) {
      stopPlayback();
      const text = `Play failed — ${errorMessage(error)}`;
      wb.log.append(text, "bad");
      showMessage(text, "bad");
    }
  }

  function transportStep(): void {
    run("Step", () => {
      if (ticker?.isRunning()) stopPlayback();
      const more = advanceOne();
      if (!more) {
        transport.setStatus(
          state.stepMode === "bsp" ? "walk complete" : "run complete",
          "muted",
        );
      } else {
        transport.setStatus("stepped", "muted");
      }
    });
  }

  function resetParticles(): void {
    const particles = state.solver.particles;
    for (const particle of particles.toArray()) state.solver.removeParticle(particle.id);
    for (const input of state.particleInputs) state.solver.addParticle(input);
    state.particleSteps = 0;
  }

  function resetRun(): void {
    stopPlayback();
    if (state.stepMode === "bsp") {
      state.bspOrder = null;
      state.bspStep = 0;
      wb.log.append("BSP walk reset — the order will be recomputed on the next Step / Play", "muted");
      showMessage("BSP walk reset.", "muted");
    } else {
      try {
        resetParticles();
        updateParticleSelect();
        wb.log.append(
          `particle field reset → ${state.solver.particles.size} particles · tick 0`,
          "muted",
        );
        showMessage(
          `Particle field reset to its ${state.solver.particles.size} initial particles.`,
          "muted",
        );
      } catch (error) {
        const text = `particle reset failed — ${errorMessage(error)}`;
        wb.log.append(text, "bad");
        showMessage(text, "bad");
      }
    }
    transport.setStatus("ready", "muted");
    paint();
  }

  /* ------------------------------ initial ------------------------------ */

  try {
    loadPreset(initialPreset.id);
    wb.log.append(
      "Drag the stage to orbit · wheel or Zoom to zoom · click the stage to cast a ray · Step walks the BSP order or advances the particle field (Step target).",
      "muted",
    );
  } catch (error) {
    const text = `initial scenario failed — ${errorMessage(error)}`;
    wb.log.append(text, "bad");
    showMessage(text, "bad");
  }

  return {
    dispose() {
      ticker?.stop();
      ticker = null;
      wb.dispose();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* App definition                                                              */
/* -------------------------------------------------------------------------- */

export const graphicsApp: AppDefinition = {
  id: "graphics",
  code: "A6",
  name: NAME,
  tagline: TAGLINE,
  summary: SUMMARY,
  useCases: USE_CASES,
  solver: "GraphicsSolver",
  mount(host) {
    return mountGraphics(host);
  },
};
