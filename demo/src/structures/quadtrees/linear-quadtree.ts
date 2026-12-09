/**
 * PHASE 6 — LinearQuadtree adapter.
 *
 * Linear quadtree: every occupied leaf is one entry in a `Map<bigint, LinearCell>` keyed by the
 * Morton code of its full-resolution cell. There is no pointer tree to walk — queries enumerate
 * occupied cells and measure their boxes. The drawing therefore pairs the cell grid, labelled by
 * code, with the code table: the code→cell mapping is the structure.
 */
import {
  LinearQuadtree,
  mortonCellBounds,
  mortonCode,
} from "@ds/quadtrees/index.ts";
import type { Bounds } from "@ds/core/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawCircles,
  drawPartition,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type { ScatterPoint } from "../spatial/spatial-viz.ts";
import {
  describeQuery,
  distanceToBox,
  formatHits,
  formatPoint,
  numberParam,
  parseEntries,
  pointParam,
  recallQuery,
  rememberQuery,
  spatialEntries,
  toXY,
} from "../spatial/shared.ts";
import type { LabeledPoint, QueryHit } from "../spatial/shared.ts";
import {
  domainOf,
  linearCellsOf,
  mortonBinary,
  mortonCellIndex,
  mortonDigits,
  mortonHex,
  parseCode,
  rectOf,
} from "./quad-viz.ts";
import type { LinearCellView } from "./quad-viz.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const BOUNDS: Bounds = { min: [0, 0], max: [10, 10] };
/** 2 bits per level → 10-bit codes (0–1023) for the demo. */
const RESOLUTION = 5;
const INITIAL_QUERY: readonly [number, number] = [6.5, 6.5];
const INITIAL_K = 3;
const DEMO_BOUNDS: Bounds = { min: [0, 0], max: [10, 10] };

const valueParam = {
  name: "value",
  type: "T",
  required: true,
  kind: "value" as const,
  placeholder: 'Q, 42, "note"',
  description: "Value stored with the point. JSON is parsed; plain text stays a string.",
};

const kParam = numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const radiusParam = numberParam("radius", "number", "Search radius.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

const resolutionParam = numberParam("resolution", "number", "Bits per axis; the cell grid is 2^resolution per side.", {
  defaultValue: "4",
  placeholder: "4",
});

function cellsOf(tree: LinearQuadtree<unknown>): LinearCellView[] {
  return (linearCellsOf(tree) ?? []).slice().sort((a, b) => (a.code < b.code ? -1 : a.code > b.code ? 1 : 0));
}

function codeLabel(code: bigint): string {
  return code.toString(16).toUpperCase();
}

/** Code table plus the bit decomposition of one cell; the teaching point of the page. */
function renderCodeTable(
  host: HTMLElement,
  cells: readonly LinearCellView[],
  visited: ReadonlySet<bigint>,
  hits: ReadonlySet<bigint>,
): void {
  const doc = host.ownerDocument;
  if (doc === undefined) return;
  const mono = "ui-monospace, SFMono-Regular, Menlo, monospace";
  const wrap = doc.createElement("div");
  wrap.style.marginTop = "10px";
  wrap.style.fontFamily = mono;
  wrap.style.fontSize = "11px";
  wrap.style.maxHeight = "220px";
  wrap.style.overflow = "auto";
  wrap.style.border = "1px solid rgba(255,255,255,0.12)";
  wrap.style.borderRadius = "6px";
  wrap.style.padding = "8px 10px";

  const title = doc.createElement("div");
  title.textContent = `Morton codes · ${cells.length} occupied cell${cells.length === 1 ? "" : "s"} · ${RESOLUTION} bits/axis (2 bits per level)`;
  title.style.marginBottom = "6px";
  title.style.opacity = "0.8";
  wrap.append(title);

  const table = doc.createElement("table");
  table.style.borderCollapse = "collapse";
  table.style.width = "100%";
  const header = doc.createElement("tr");
  for (const text of ["code", "binary (x y per level)", "quadrant digits", "cell x,y", "pts", ""]) {
    const th = doc.createElement("th");
    th.textContent = text;
    th.style.textAlign = "left";
    th.style.padding = "2px 8px 4px 0";
    th.style.opacity = "0.65";
    th.style.fontWeight = "500";
    header.append(th);
  }
  table.append(header);

  for (const cell of cells) {
    const row = doc.createElement("tr");
    const hit = hits.has(cell.code);
    const seen = visited.has(cell.code);
    if (hit) row.style.background = "rgba(90,212,138,0.12)";
    else if (seen) row.style.background = "rgba(255,180,84,0.12)";
    const values = [
      mortonHex(cell.code),
      mortonBinary(cell.code, RESOLUTION),
      mortonDigits(cell.code, RESOLUTION)
        .slice()
        .reverse()
        .join("→"),
      (() => {
        const index = mortonCellIndex(cell.code, RESOLUTION);
        return `${index.x},${index.y}`;
      })(),
      String(cell.entries.length),
      hit ? "hit" : seen ? "visited" : "",
    ];
    for (const text of values) {
      const td = doc.createElement("td");
      td.textContent = text;
      td.style.padding = "1px 8px 1px 0";
      td.style.whiteSpace = "nowrap";
      td.style.opacity = hit || seen ? "1" : "0.75";
      row.append(td);
    }
    table.append(row);
  }
  wrap.append(table);

  const focus = cells.find((cell) => hits.has(cell.code)) ?? cells.find((cell) => visited.has(cell.code)) ?? cells[0];
  if (focus !== undefined) {
    const index = mortonCellIndex(focus.code, RESOLUTION);
    const detail = doc.createElement("div");
    detail.style.marginTop = "8px";
    detail.style.paddingTop = "6px";
    detail.style.borderTop = "1px dashed rgba(255,255,255,0.14)";
    detail.style.lineHeight = "1.7";
    const digits = mortonDigits(focus.code, RESOLUTION);
    detail.textContent =
      `decompose ${mortonHex(focus.code)} = 0b${focus.code.toString(2).padStart(RESOLUTION * 2, "0")}: ` +
      `x bits ${index.x.toString(2).padStart(RESOLUTION, "0")} (${index.x}), ` +
      `y bits ${index.y.toString(2).padStart(RESOLUTION, "0")} (${index.y}); ` +
      `quadrant digits MSB→LSB ${digits.slice().reverse().join("")}. ` +
      `cell x∈[${(index.x * 10 / 2 ** RESOLUTION).toFixed(2)}, ${((index.x + 1) * 10 / 2 ** RESOLUTION).toFixed(2)}] ` +
      `y∈[${(index.y * 10 / 2 ** RESOLUTION).toFixed(2)}, ${((index.y + 1) * 10 / 2 ** RESOLUTION).toFixed(2)}]`;
    wrap.append(detail);
  }

  host.append(wrap);
}

export const linearQuadtree = defineStructure<LinearQuadtree<unknown>>({
  meta: {
    id: "linear-quadtree",
    name: "LinearQuadtree",
    module: "quadtrees",
    phase: 6,
    family: "Morton-code leaf map",
    summary:
      "A pointer-free quadtree that stores each occupied full-resolution cell (always at maxDepth) in a map keyed by its Morton (Z-order) code; there are no internal nodes, so the tree is implicit in the integer keys.",
    useCases:
      "Useful as a technique more than as this class: Morton/Z-order codes are the standard way to turn 2-D/3-D positions into sortable integer keys for B-trees, key-value stores, on-disk tiles and GPU sorting (LBVH construction sorts Morton codes, as this library's BVH does). Storing only occupied cells with no child pointers is compact and easy to serialize or shard by key range. This implementation keeps cells in a hash map and answers every query by measuring all occupied cells' boxes, so each query costs O(c) and, as an in-memory query index, it loses to a PR quadtree or kd-tree once many cells are occupied. Use it when you need the cell codes themselves (storage keys, joins, sorting); use a pointer quadtree or kd-tree for fast in-memory range and k-NN queries.",
    complexity: [
      { operation: "insert", bound: "O(1) avg + O(maxDepth) encode", note: "compute the Morton code and append to its cell's bucket" },
      { operation: "delete", bound: "O(b) + O(maxDepth) encode", note: "remove from the cell's bucket; an emptied cell leaves the map" },
      { operation: "nearest", bound: "O(c + v log c)", note: "measure and heapify all c occupied cell boxes, then pop cells nearest-first (v visited) and scan their buckets until pruned" },
      { operation: "range", bound: "O(c + k)", note: "measures every occupied cell's box against the ball; no descent" },
      { operation: "search", bound: "O(c + k)", note: "box test over every occupied cell, then scans the hit buckets" },
      { operation: "codesInOrder", bound: "O(c) cached / O(c log c) after a change" },
      { operation: "build", bound: "O(n · maxDepth)" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Codes are bigint with 2 bits per level; maxDepth is at most 30, so a code is at most 60 bits — a fixed resolution, not an arbitrary coordinate space.",
      "Every occupied cell sits at maxDepth (5 here, a 32×32 grid): there is no adaptive subdivision and no coarse cell, so points that share a fine cell share one bucket and every other occupied fine cell costs its own map entry.",
      "Queries enumerate every occupied cell rather than descending a tree, so a large occupied cell set costs O(c) even when the query is small.",
      "leafCapacity is ignored by this structure.",
      "The universe is fixed at construction; points outside [0,0]–[10,10] throw RangeError.",
      "Bit layout matters: x occupies the low bit of each 2-bit digit, and a reader needs the same interleave, universe and resolution to decode a code into the same cell.",
    ],
    tags: ["quadtree", "linear quadtree", "morton code", "z-order", "spatial", "2-D"],
  },

  factory: {
    create: (ctx) => {
      const tree = new LinearQuadtree<unknown>({
        dimensions: DIMENSIONS,
        bounds: BOUNDS,
        maxDepth: RESOLUTION,
      });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      const start = [INITIAL_QUERY[0], INITIAL_QUERY[1]];
      const results = tree.nearest(start, INITIAL_K);
      const radius = Math.max(0, ...results.map((result) => result.distance));
      const visited = cellsOf(tree)
        .filter((cell) => boxDistance(cell.bounds, start) <= radius)
        .map((cell) => cellCenterOf(cell));
      rememberQuery(tree, {
        kind: "nearest",
        point: start,
        k: INITIAL_K,
        hits: results.map((result) => ({ value: result.value, distance: result.distance })),
        visited,
      });
      return tree;
    },
    initialState:
      "16 labelled points inserted into [0,0]–[10,10] at resolution 5, so each point owns one Morton-coded cell out of 32×32 possible cells. The initial query is nearest([6.5, 6.5], 3); the table below the grid decomposes the highlighted codes into x/y bits.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Compute the point's full-resolution Morton code and append the value to that cell.",
      params: [pointParam("point", "Coordinates to insert; must lie inside the fixed universe."), valueParam],
      invoke: (tree, args) => {
        const result = tree.insert(arg(args, 0, "point"), arg(args, 1, "value"));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(point: Point, value?: T): boolean",
      doc: "Remove the oldest entry at a point; the cell leaves the map when it becomes empty.",
      params: [
        pointParam("point", "Exact coordinates of the entry to remove."),
        {
          name: "value",
          type: "T",
          required: false,
          kind: "value",
          placeholder: "(optional)",
          description: "When given, only an entry with this exact value is removed.",
        },
      ],
      invoke: (tree, args) => {
        const result = tree.delete(arg(args, 0, "point"), optArg(args, 1));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Measure every occupied cell, visit them nearest-first and stop when the k-th distance prunes the rest.",
      params: [pointParam("point", "Query point."), kParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = tree.nearest(point, k);
        const radius = results.length === 0 ? 0 : Math.max(...results.map((result) => result.distance));
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: cellsOf(tree)
            .filter((cell) => boxDistance(cell.bounds, point) <= radius)
            .map((cell) => cellCenterOf(cell)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point by scanning occupied cells whose box the disc reaches.",
      params: [pointParam("point", "Centre of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: cellsOf(tree)
            .filter((cell) => boxDistance(cell.bounds, point) <= radius)
            .map((cell) => cellCenterOf(cell)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed box by testing each occupied cell's bounds.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.search({ min, max });
        const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const hits: QueryHit[] = results.map((value) => ({ value, distance: distanceToBox(center, min, max) }));
        rememberQuery(tree, {
          kind: "box",
          min,
          max,
          hits,
          visited: cellsOf(tree)
            .filter(
              (cell) =>
                (cell.bounds.max[0] as number) >= (min[0] as number) &&
                (cell.bounds.min[0] as number) <= (max[0] as number) &&
                (cell.bounds.max[1] as number) >= (min[1] as number) &&
                (cell.bounds.min[1] as number) <= (max[1] as number),
            )
            .map((cell) => cellCenterOf(cell)),
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents by inserting the given point/value pairs in order.",
      params: [
        {
          name: "points",
          type: "Iterable<[Point, T]>",
          required: true,
          kind: "json",
          placeholder: '[[[1, 2], "A"], [[4, 5], "B"]]',
          description: "JSON array of [point, value] pairs; bare points get labels P1, P2, ….",
        },
      ],
      invoke: (tree, args) => {
        const entries = parseEntries(arg(args, 0, "points"), DIMENSIONS) as LabeledPoint[];
        const result = tree.build(entries);
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "mortonCode",
      signature: "mortonCode(point: Point): bigint",
      doc: "The full-resolution Morton code of the cell that stores the point.",
      params: [pointParam("point", "Point to encode.")],
      invoke: (tree, args) => tree.mortonCode(arg(args, 0, "point")),
      resultKind: "string",
      formatResult: (value) => {
        const code = value as bigint;
        return `${mortonHex(code)} · 0b${code.toString(2).padStart(RESOLUTION * 2, "0")}`;
      },
    },
    {
      name: "codesInOrder",
      signature: "codesInOrder(): bigint[]",
      doc: "Occupied Morton codes in ascending order — spatial order, and the table's order.",
      invoke: (tree) => tree.codesInOrder(),
      resultKind: "list",
      formatResult: (value) => (value as bigint[]).map((code) => mortonHex(code)).join(" · ") || "no cells",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "depth",
      signature: "get depth(): number",
      doc: "Always the full resolution while non-empty, because every cell is a leaf at maxDepth.",
      invoke: (tree) => tree.depth,
      resultKind: "number",
    },
    {
      name: "maxDepth",
      signature: "readonly maxDepth: number",
      doc: "Code resolution: 2 bits per level.",
      invoke: (tree) => tree.maxDepth,
      resultKind: "number",
    },
    {
      name: "bounds",
      signature: "readonly bounds: Bounds",
      doc: "The fixed closed universe the codes quantize.",
      invoke: (tree) => ({ min: [...tree.bounds.min], max: [...tree.bounds.max] }),
      resultKind: "json",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when no cell is occupied.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every cell and entry.",
      invoke: (tree) => {
        const result = tree.clear();
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the live values in insertion order.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the versioned JSON record, including the universe and resolution.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, every code's cell bounds, and that each entry hashes to its code.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?: Partial<QuadtreeOptions>): LinearQuadtree<T>",
      doc: "Rebuild a linear quadtree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"LinearQuadtree","version":1,...}',
          description: "Serialized LinearQuadtree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = LinearQuadtree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    {
      name: "mortonCode",
      signature: "mortonCode(point: Point, bounds: Bounds, resolution: number): bigint",
      doc: "Module helper: interleave the quantized x/y digits of a point into a code (demo universe [0,10]²).",
      params: [
        pointParam("point", "Point to encode inside the demo universe."),
        numberParam("resolution", "number", "Bits per axis.", { defaultValue: "4", placeholder: "4" }),
      ],
      invoke: (args) => {
        const point = args[0] as number[];
        const resolution = args[1] as number;
        const code = mortonCode(point, DEMO_BOUNDS, resolution);
        const cell = mortonCellBounds(code, DEMO_BOUNDS, resolution);
        const round = (value: number): number => Number(value.toFixed(3));
        return `${mortonHex(code)} = 0b${code.toString(2).padStart(resolution * 2, "0")} · cell ` +
          `[${round(cell.min[0] as number)}, ${round(cell.min[1] as number)}]–` +
          `[${round(cell.max[0] as number)}, ${round(cell.max[1] as number)}]`;
      },
      resultKind: "string",
    },
    {
      name: "mortonCellBounds",
      signature: "mortonCellBounds(code: bigint, resolution: number): Bounds",
      doc: "Module helper: decode a code back to the closed box of its cell (demo universe [0,10]²).",
      params: [
        {
          name: "code",
          type: "bigint",
          required: true,
          kind: "string",
          placeholder: "0x1f",
          description: "Morton code as 31, 0x1f or 0b11111.",
        },
        resolutionParam,
      ],
      invoke: (args) => {
        const bounds = mortonCellBounds(parseCode(args[0]), DEMO_BOUNDS, args[1] as number);
        return { min: bounds.min, max: bounds.max };
      },
      resultKind: "json",
    },
  ],

  visualizer: {
    view: "Cells + Morton codes",
    note: "Draws the real private `cells` map: each rectangle is an occupied full-resolution cell, labelled with its Morton code in hex, and the table lists the same codes with their interleaved bits, quadrant digits and cell x/y. There is no tree to read — the map is the structure. Visited codes are cells whose box the query shape reaches (a superset of the library's pruned nearest walk); hit codes contain a returned point. Codes at resolution 5 are 0–1023; nothing is hidden.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const cells = linearCellsOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0 || cells === null || cells.length === 0) {
        renderSpatialEmpty(
          host,
          cells === null
            ? "linear-quadtree internals are not reachable on this instance — cannot draw the cell map"
            : "empty linear quadtree — insert a point or run build()",
        );
        return;
      }

      const points: ScatterPoint[] = entries.map((entry) => ({
        ...toXY(entry.point),
        label: valueLabel(entry.value),
        title: `${valueLabel(entry.value)} · ${formatPoint(entry.point)}`,
      }));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      for (const point of points) {
        if (point.label !== undefined && hitLabels.has(point.label)) point.tone = "good";
      }

      const sorted = cells.slice().sort((a, b) => (a.code < b.code ? -1 : a.code > b.code ? 1 : 0));
      const hitCodes = new Set<bigint>();
      for (const cell of sorted) {
        if (cell.entries.some((entry) => hitLabels.has(valueLabel(entry.value)))) hitCodes.add(cell.code);
      }
      const reach =
        query === undefined
          ? 0
          : query.kind === "radius"
            ? query.radius
            : query.kind === "nearest" && query.hits.length > 0
              ? Math.max(...query.hits.map((hit) => hit.distance))
              : 0;
      const visitedCodes = new Set<bigint>();
      for (const cell of sorted) {
        if (hitCodes.has(cell.code)) {
          visitedCodes.add(cell.code);
          continue;
        }
        if (query === undefined) continue;
        if (query.kind === "box") {
          if (
            (cell.bounds.max[0] as number) >= (query.min[0] as number) &&
            (cell.bounds.min[0] as number) <= (query.max[0] as number) &&
            (cell.bounds.max[1] as number) >= (query.min[1] as number) &&
            (cell.bounds.min[1] as number) <= (query.max[1] as number)
          ) {
            visitedCodes.add(cell.code);
          }
        } else if (boxDistance(cell.bounds, query.point) <= reach) {
          visitedCodes.add(cell.code);
        }
      }

      const chart = createSpatialChart(host, {
        points,
        domain: domainOf(tree.bounds),
        caption: `linear quadtree · resolution ${RESOLUTION} (${2 ** RESOLUTION}×${2 ** RESOLUTION} cells) · ${sorted.length} occupied of ${4 ** RESOLUTION} possible codes · ${tree.size} point${tree.size === 1 ? "" : "s"} · ${describeQuery(query)}`,
        minWidth: 560,
      });

      drawPartition(
        chart,
        sorted.map((cell) =>
          rectOf(cell.bounds, {
            depth: RESOLUTION,
            tone: hitCodes.has(cell.code) ? "good" : visitedCodes.has(cell.code) ? "hot" : "normal",
            dashed: visitedCodes.has(cell.code) && !hitCodes.has(cell.code),
            opacity: hitCodes.has(cell.code) ? 0.2 : visitedCodes.has(cell.code) ? 0.12 : 0.05,
            label: codeLabel(cell.code),
          }),
        ),
        { labels: true },
      );

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "radius") {
        drawCircles(chart, [{ ...toXY(query.point), r: query.radius, label: `r=${query.radius}`, tone: "hot" }]);
      }
      if (query?.kind === "nearest" && query.hits.length > 0) {
        const radius = Math.max(...query.hits.map((hit) => hit.distance));
        drawCircles(chart, [
          { ...toXY(query.point), r: radius, label: `k=${query.k} · r=${radius.toFixed(2)}`, tone: "hot" },
        ]);
      }
      if (query !== undefined && query.kind !== "box") {
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      drawScatter(chart, points);

      chart.legend([
        { label: "occupied cell · Morton code", color: "#8fb4ff", shape: "line" },
        { label: "cell a query visits", color: "#ffb454", shape: "dashed" },
        { label: "cell containing a hit", color: "#5ad48a", shape: "line" },
      ]);

      renderCodeTable(host, sorted, visitedCodes, hitCodes);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const cells = linearCellsOf(tree) ?? [];
    const query = recallQuery(tree);
    const occupancy = cells.length === 0 ? 0 : tree.size / cells.length;
    return [
      { label: "size", value: String(tree.size) },
      { label: "depth / resolution", value: `${tree.depth} / ${tree.maxDepth}`, hint: "every occupied cell is a full-resolution leaf" },
      { label: "occupied cells", value: `${cells.length} of ${4 ** tree.maxDepth} possible codes` },
      { label: "occupancy", value: `avg ${occupancy.toFixed(2)} entries per occupied cell` },
      { label: "last query", value: describeQuery(query), hint: `${query?.hits.length ?? 0} highlighted` },
    ];
  },
});

/* -------------------------------------------------------------------------- */
/* Local helpers                                                               */
/* -------------------------------------------------------------------------- */

function boxDistance(bounds: Bounds, point: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < 2; axis++) {
    const coordinate = point[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const delta = coordinate < min ? min - coordinate : coordinate > max ? coordinate - max : 0;
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

function cellCenterOf(cell: LinearCellView): { x: number; y: number } {
  return {
    x: ((cell.bounds.min[0] as number) + (cell.bounds.max[0] as number)) / 2,
    y: ((cell.bounds.min[1] as number) + (cell.bounds.max[1] as number)) / 2,
  };
}
