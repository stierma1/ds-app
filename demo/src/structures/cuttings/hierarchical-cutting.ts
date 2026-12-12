/**
 * PHASE 7 — HierarchicalCutting adapter.
 *
 * A (1/r)-cutting of an arrangement is refined level by level: every level re-cuts the cells of
 * the level above, and a point location descends by testing only the few hyperplanes that cross
 * the cell it is in. The drawing reads the REAL hierarchy from `root` (each node stores its cell
 * as a polygon of supporting lines) and the real `lines` table that turns those symbolic vertices
 * into coordinates, so the cells, the descent path and the line classification are exact.
 *
 * `buildCutting` is also exposed here: it returns a flat `Cutting` object (an interface, not a
 * registered class), so the page draws its cells in a second chart and prints the summary.
 */
import {
  HierarchicalCutting,
  buildArrangementLocator,
  buildCutting,
  buildHierarchicalCutting,
} from "@ds/cuttings/index.ts";
import type { Cutting } from "@ds/cuttings/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StaticMethodDescriptor } from "../../registry/types.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";
import { computeDomain } from "../spatial/spatial-viz.ts";
import {
  TONE,
  createSpatialChart,
  drawHyperplane,
  drawPolygon,
  drawScatter,
  hyperplanesParam,
  queryPointParam,
  readHyperplanes,
  readPoint,
  recallQuery,
  rememberQuery,
  renderSpatialEmpty,
} from "./shared.ts";

interface CellNode {
  polygon?: number[];
  positive: number[];
  negative: number[];
  touching: number[];
  crossing: number[];
  split: number;
  plus?: CellNode;
  minus?: CellNode;
}

interface LinesTable {
  a: number[];
  b: number[];
  c: number[];
  inputCount: number;
  coordinates(i: number, j: number): number[];
  pointSide(k: number, point: readonly number[]): number;
}

function internals(tree: object): { root?: CellNode; lines?: LinesTable } {
  return tree as unknown as { root?: CellNode; lines?: LinesTable };
}

/** Real cell vertices: each polygon edge is the intersection of consecutive supporting lines. */
function cellVertices(cell: CellNode, lines: LinesTable): Array<[number, number]> {
  const polygon = cell.polygon ?? [];
  const vertices: Array<[number, number]> = [];
  for (let index = 0; index < polygon.length; index++) {
    const first = polygon[index] as number;
    const second = polygon[(index + 1) % polygon.length] as number;
    const point = lines.coordinates(first, second);
    vertices.push([point[0] as number, point[1] as number]);
  }
  return vertices;
}

let preview: { cutting: Cutting; r: number } | null = null;

export const hierarchicalCutting = defineStructure<HierarchicalCutting>({
  meta: {
    id: "hierarchical-cutting",
    name: "HierarchicalCutting",
    module: "cuttings",
    phase: 7,
    family: "Hierarchical arrangement cutting / point location",
    summary:
      "A hierarchy of (1/r)-cuttings: each level refines the cells of the previous one so every cell is crossed by at most a 1/r fraction of the hyperplanes, and point location walks down that hierarchy testing only the crossing lines.",
    useCases:
      "Hierarchical cuttings are the standard tool for point location in an arrangement of hyperplanes, for ray shooting, and as the secondary structure inside range-searching data structures — locating a query point in a CAD model's arrangement, deciding which side of many constraints a configuration lies on, or choosing the cell of a power-diagram/linear-programming arrangement. They are also the building block of Matousek's simplex range searching: a cutting hierarchy trades O(n^d) space for O(log n) depth and O(n^{1/d}) crossing. The trade-off is against a flat cutting: a single (1/r)-cutting has cells crossed by at most n/r hyperplanes and costs O(r^d) space, while a hierarchy pays O(log n) levels of storage but locates a point in O(log n) time instead of scanning the flat cutting's cells; against brute-force sign testing of all n hyperplanes (O(n) per point), the hierarchy is asymptotically better whenever many points are located, but it is heavier to build and its cells need exact arithmetic.",
    complexity: [
      { operation: "build", bound: "O(n^{d+1}) expected in 2-D for the full hierarchy", note: "random-sampling refinement per level; construction is reproducible with a seed" },
      { operation: "locate (point location)", bound: "O(log n) expected", note: "descends the hierarchy; only hyperplanes crossing the current cell are tested" },
      { operation: "space", bound: "O(n^{1+ε})", note: "all levels' cells are stored; the demo's 2-D case stores O(n²) entries" },
      { operation: "validate", bound: "O(cells · n)", note: "recomputes every cell exactly and checks the classification lists" },
      { operation: "getters (order, levels, dimensions)", bound: "O(1)" },
    ],
    caveats: [
      "The cutting parameter r and the sampling are randomized (seeded in this demo): a different seed builds a different hierarchy with the same guarantee in expectation. The bound is expected, not worst case.",
      "2-D cells are exact polygons of supporting lines; the 3-D path uses floating-point tetrahedra with a widened touching band, so it is only as robust as its epsilon.",
      "A hierarchy is built for a fixed hyperplane set; inserting a line invalidates the structure. Rebuild after any change.",
      "`buildCutting` returns a `Cutting` interface object (not a registered class): its cells are drawn in the secondary chart and its summary is printed, but it cannot become the live instance.",
      "The page draws cells down to a depth cap for legibility; the descent path is real, the omitted deeper cells are counted in the caption.",
    ],
    tags: ["computational geometry", "cutting", "arrangement", "point location", "ray shooting", "randomized"],
  },
  factory: {
    create() {
      const hyperplanes = readHyperplanes([
        { normal: [1, 0], offset: 2.4 },
        { normal: [0, 1], offset: 3.6 },
        { normal: [1, 1], offset: 6.3 },
        { normal: [1, -1], offset: 1.1 },
        { normal: [0.6, 1], offset: 4.7 },
        { normal: [1, -0.4], offset: 5.1 },
        { normal: [0.3, 1], offset: 2.4 },
      ]);
      const tree = new HierarchicalCutting(hyperplanes, { dimensions: 2, rng: 0x5eed });
      rememberQuery(tree, { hits: [], label: "no locate yet" });
      return tree;
    },
    initialState:
      "7 lines in the plane (axis-aligned, diagonal and shallow slopes), built into a seeded hierarchical cutting; the default query point sits well inside the arrangement.",
  },
  methods: [
    {
      name: "locate",
      signature: "locate(point): { above, below, on }",
      doc: "Classify every hyperplane at the point by descending the real hierarchy; signs are exact in 2-D.",
      params: [queryPointParam],
      invoke: (tree, args) => {
        const point = readPoint(args[0], "point");
        const location = tree.locate(point);
        rememberQuery(tree, {
          hits: [...location.above.map((index) => `+${index}`), ...location.below.map((index) => `-${index}`)],
          label: `locate(${trimNumber(point[0])}, ${trimNumber(point[1])}): ${location.above.length} above, ${location.below.length} below, ${location.on.length} on`,
        });
        return location;
      },
      resultKind: "json",
    },
    { name: "dimensions", signature: "readonly dimensions: number", doc: "Ambient dimension (2 here).", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "order", signature: "readonly order: number", doc: "Number of hyperplanes in the arrangement.", invoke: (tree) => tree.order, resultKind: "number" },
    { name: "levels", signature: "readonly levels: number", doc: "Depth of the cutting hierarchy.", invoke: (tree) => tree.levels, resultKind: "number" },
    { name: "validate", signature: "validate(): true | string", doc: "Recompute every cell and check the classification lists and splits.", invoke: (tree) => tree.validate() },
  ],
  statics: [
    {
      name: "buildHierarchicalCutting",
      signature: "buildHierarchicalCutting(hyperplanes, options?): HierarchicalCutting",
      doc: "Build a hierarchical cutting (a registered class) from a hyperplane array and an optional seed.",
      params: [hyperplanesParam, numberParam("seed", "number", "Seed for the random-sampling refinement.", { defaultValue: "2411", integer: true })],
      invoke: (args) => {
        const hyperplanes = readHyperplanes(args[0]);
        const seed = arg<number>(args, 1, "seed");
        const tree = buildHierarchicalCutting(hyperplanes, { dimensions: 2, rng: seed });
        rememberQuery(tree, { hits: [], label: "rebuilt from statics" });
        return tree;
      },
      returnsInstance: true,
    },
    {
      name: "buildArrangementLocator",
      signature: "buildArrangementLocator(hyperplanes, options?): ArrangementLocator",
      doc: "Same constructor returned through the point-location interface (still a HierarchicalCutting).",
      params: [hyperplanesParam, numberParam("seed", "number", "Seed for the refinement.", { defaultValue: "2411", integer: true })],
      invoke: (args) => {
        const hyperplanes = readHyperplanes(args[0]);
        const seed = arg<number>(args, 1, "seed");
        return buildArrangementLocator(hyperplanes, { dimensions: 2, rng: seed });
      },
      returnsInstance: true,
    },
    {
      name: "buildCutting",
      signature: "buildCutting(hyperplanes, r, options?): Cutting",
      doc: "Build one flat (1/r)-cutting. The result is a `Cutting` interface object, not an exported class, so it is summarized here and drawn in the page's preview chart.",
      params: [
        hyperplanesParam,
        numberParam("r", "number", "Cutting parameter r (cells crossed by a 1/r fraction).", { defaultValue: "4", integer: true }),
        numberParam("seed", "number", "Seed for the sampling.", { defaultValue: "2411", integer: true }),
      ],
      invoke: (args) => {
        const hyperplanes = readHyperplanes(args[0]);
        const r = arg<number>(args, 1, "r");
        const seed = arg<number>(args, 2, "seed");
        const cutting = buildCutting(hyperplanes, r, { dimensions: 2, rng: seed });
        preview = { cutting, r };
        const maxCrossing = cutting.cells.reduce((max, cell) => Math.max(max, cell.crossing.length), 0);
        return `Cutting (interface object) · dimensions ${cutting.dimensions} · r=${cutting.r} · ${cutting.cells.length} cells · max crossing ${maxCrossing} · bounds [${cutting.bounds.min.map((value) => trimNumber(value)).join(", ")}]…[${cutting.bounds.max.map((value) => trimNumber(value)).join(", ")}]`;
      },
      formatResult: (value) => String(value),
    },
  ],
  visualizer: {
    view: "Real cutting cells + descent path + flat buildCutting preview",
    note: "Cells are the real hierarchy nodes' polygons converted from symbolic supporting lines; the descent path is replayed with the library's exact `pointSide`. The lower chart is a flat `buildCutting` result kept as an interface object, not a live instance.",
    render(host, tree) {
      const { root, lines } = internals(tree);
      if (root === undefined || lines === undefined) {
        renderSpatialEmpty(host, "cutting hierarchy exposes no cells — cannot draw the real arrangement");
        return;
      }
      renderHierarchy(host, tree, root, lines);
      if (preview !== null) {
        const secondary = document.createElement("div");
        secondary.style.marginTop = "18px";
        host.append(secondary);
        renderCutting(secondary, preview.cutting, preview.r);
      }
    },
    dispose(host) {
      host.replaceChildren();
      preview = null;
    },
  },
  deriveState: (tree) => {
    const { root, lines } = internals(tree);
    const query = recallQuery(tree);
    const stats = cellStats(root);
    const located = query?.label.includes("locate") === true;
    return [
      { label: "order", value: String(tree.order), hint: "hyperplanes in the arrangement" },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "levels", value: String(tree.levels), hint: "depth of the cutting hierarchy" },
      { label: "cells (drawn)", value: String(stats.cells), hint: stats.truncated ? "drawing capped" : `${stats.leaves} leaves` },
      { label: "max leaf crossing", value: String(stats.maxCrossing), hint: "lines crossing the deepest cells" },
      { label: "cost bound", value: "O(log n) locate", hint: "cells crossed by O(r^{1/d}) = O(√r) lines in 2-D" },
      { label: "last locate", value: located ? query?.label ?? "—" : query?.label ?? "no locate yet" },
      { label: "preview cutting", value: preview === null ? "none" : `r=${preview.r}, ${preview.cutting.cells.length} cells`, hint: preview === null ? "run buildCutting" : "flat object drawn below" },
      { label: "symbolic vertices", value: `${stats.vertices}`, hint: "polygon corners resolved through the exact lines table" },
    ];
  },
});

function cellStats(root: CellNode | undefined): { cells: number; leaves: number; maxCrossing: number; truncated: boolean; vertices: number } {
  const stats = { cells: 0, leaves: 0, maxCrossing: 0, truncated: false, vertices: 0 };
  if (root === undefined) return stats;
  const stack: CellNode[] = [root];
  while (stack.length > 0) {
    if (stats.cells >= 400) {
      stats.truncated = true;
      break;
    }
    const node = stack.pop() as CellNode;
    stats.cells += 1;
    stats.vertices += (node.polygon ?? []).length;
    if (node.split < 0) {
      stats.leaves += 1;
      stats.maxCrossing = Math.max(stats.maxCrossing, node.crossing.length);
    }
    if (node.plus !== undefined) stack.push(node.plus);
    if (node.minus !== undefined) stack.push(node.minus);
  }
  return stats;
}

function renderHierarchy(host: HTMLElement, tree: HierarchicalCutting, root: CellNode, lines: LinesTable): void {
  const query = recallQuery(tree);
  const locatedPoint = parseQueryPoint(query?.label);
  const point = locatedPoint ?? [3.6, 3.2];
  // Walk the real descent path: at each cell test only its splitting line.
  const path: CellNode[] = [];
  let current: CellNode | undefined = root;
  let depth = 0;
  while (current !== undefined && depth < 12) {
    path.push(current);
    if (current.split < 0) break;
    const side = lines.pointSide(current.split, point);
    current = side > 0 ? current.plus : side < 0 ? current.minus : current.plus ?? current.minus;
    depth += 1;
  }
  const pathSet = new Set(path);
  const cells: Array<{ node: CellNode; vertices: Array<[number, number]>; depth: number }> = [];
  const stack: Array<{ node: CellNode; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0 && cells.length < 120) {
    const item = stack.pop() as { node: CellNode; depth: number };
    if (item.depth > 3) continue;
    cells.push({ node: item.node, vertices: cellVertices(item.node, lines), depth: item.depth });
    if (item.node.plus !== undefined) stack.push({ node: item.node.plus, depth: item.depth + 1 });
    if (item.node.minus !== undefined) stack.push({ node: item.node.minus, depth: item.depth + 1 });
  }
  const allPoints = cells.flatMap((cell) => cell.vertices.map((vertex) => ({ x: vertex[0], y: vertex[1] })));
  allPoints.push({ x: point[0] as number, y: point[1] as number });
  const domain = computeDomain(allPoints, { padFraction: 0.06 });
  const chart = createSpatialChart(host, {
    domain,
    points: allPoints,
    caption: `Hierarchical cutting · ${tree.order} lines · ${tree.levels} level(s) · ${cells.length} cells drawn · query (${trimNumber(point[0] as number)}, ${trimNumber(point[1] as number)}) · path depth ${path.length} · cost O(√r) crossing per cell`,
    minWidth: 640,
  });
  // Real cells, deepest first so the path highlight sits on top.
  for (const cell of [...cells].sort((a, b) => b.depth - a.depth)) {
    if (cell.vertices.length < 3) continue;
    const onPath = pathSet.has(cell.node);
    drawPolygon(chart, cell.vertices, {
      stroke: onPath ? TONE.hot : cell.depth === 0 ? TONE.normal : TONE.dim,
      fill: onPath ? "rgba(255,180,84,0.12)" : "none",
      opacity: onPath ? 0.95 : 0.35,
      width: onPath ? 2 : 1,
      label: cell.node.split >= 0 ? undefined : `×${cell.node.crossing.length}`,
    });
  }
  // Hyperplanes, colored by the real locate() classification where available.
  const location = tree.locate(point);
  const above = new Set(location.above);
  const below = new Set(location.below);
  const on = new Set(location.on);
  for (let index = 0; index < tree.order; index++) {
    const tone = on.has(index) ? "good" : above.has(index) ? "normal" : below.has(index) ? "hot" : "dim";
    const line = { normal: [lines.a[index] as number, lines.b[index] as number] as [number, number], offset: lines.c[index] as number };
    drawHyperplane(chart, line, { tone, label: `#${index}`, opacity: on.has(index) ? 1 : 0.7 });
  }
  drawScatter(chart, [{ x: point[0] as number, y: point[1] as number, label: "q", tone: "hot", radius: 6 }]);
  chart.legend([
    { label: "cell polygon (real)", color: TONE.normal, shape: "line" },
    { label: "descent path cell", color: TONE.hot, shape: "line" },
    { label: "above the point", color: "#8aa0ff", shape: "line" },
    { label: "below the point", color: "#ffb454", shape: "line" },
    { label: "line through the point", color: "#5ad48a", shape: "line" },
  ]);
}

function parseQueryPoint(label: string | undefined): [number, number] | undefined {
  if (label === undefined) return undefined;
  const match = /locate\(([^,]+), ([^)]+)\)/.exec(label);
  if (match === null) return undefined;
  const x = Number(match[1]);
  const y = Number(match[2]);
  return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : undefined;
}

function renderCutting(host: HTMLElement, cutting: Cutting, r: number): void {
  const points: Array<{ x: number; y: number }> = [];
  for (const cell of cutting.cells) {
    for (const vertex of cell.vertices) points.push({ x: vertex[0] as number, y: vertex[1] as number });
  }
  const domain = computeDomain(points, { padFraction: 0.05 });
  const chart = createSpatialChart(host, {
    domain,
    points,
    caption: `buildCutting preview · (1/${r})-cutting · ${cutting.cells.length} cells · the number in each cell is how many lines cross it`,
    minWidth: 640,
  });
  for (const cell of cutting.cells) {
    const vertices = cell.vertices.map((vertex) => [vertex[0] as number, vertex[1] as number] as [number, number]);
    const crossing = cell.crossing.length;
    drawPolygon(chart, vertices, {
      stroke: crossing === 0 ? TONE.good : crossing > 2 ? TONE.bad : TONE.normal,
      fill: crossing === 0 ? "rgba(90,212,138,0.05)" : crossing > 2 ? "rgba(255,118,118,0.06)" : "rgba(138,160,255,0.05)",
      opacity: 0.8,
      label: String(crossing),
    });
  }
  chart.legend([
    { label: "0 crossing lines", color: "#5ad48a", shape: "line" },
    { label: "1–2 crossing lines", color: "#8aa0ff", shape: "line" },
    { label: ">2 crossing lines", color: "#ff7676", shape: "line" },
  ]);
}
