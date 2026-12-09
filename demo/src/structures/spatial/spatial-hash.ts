/**
 * PHASE 6 — SpatialHash adapter.
 *
 * Draws the REAL hash grid: each cell's count is the length of its bucket in the live private
 * `_cells` map, keyed `"floor(x/cellSize),floor(y/cellSize)"`. A box (or Euclidean radius) query
 * enumerates the intersecting cells, so the highlighted cells are the ones the library actually
 * walks. Nearest-neighbour search is a LINEAR scan for every metric — the structure has no cell
 * distance bound — and the drawing shows that scan instead of pretending there is pruning.
 *
 * The library also falls back to a linear scan when a cell enumeration would visit more cells than
 * there are stored entries (or more than 200 000); the caption says when that happened.
 */
import { SpatialHash, euclideanDistance } from "@ds/spatial/index.ts";
import { theme } from "../../viz/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  drawCircles,
  drawGrid,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "./spatial-viz.ts";
import type { Domain, Pt, ScatterPoint } from "./spatial-viz.ts";
import {
  describeQuery,
  distanceStatics,
  distanceToBox,
  formatHits,
  formatPoint,
  numberParam,
  parseEntries,
  parsePoint,
  pointParam,
  recallQuery,
  rememberQuery,
  spatialEntries,
  toXY,
} from "./shared.ts";
import type { LabeledPoint, QueryHit } from "./shared.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const CELL_SIZE = 2.5;
/** Library budget: more enumerated cells than this and `collectCells` gives up. */
const MAX_CELL_SCAN = 200_000;
const INITIAL_BOX: readonly [number, number, number, number] = [4.5, 4.5, 8.5, 8.5];

/* -------------------------------------------------------------------------- */
/* Real-grid access                                                            */
/* -------------------------------------------------------------------------- */

interface HashEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

function cellsOf(hash: SpatialHash<unknown>): Map<string, HashEntryView[]> | null {
  const cells = (hash as unknown as { _cells?: Map<string, HashEntryView[]> })._cells;
  return cells instanceof Map ? cells : null;
}

const cellKey = (ix: number, iy: number): string => `${ix},${iy}`;

/** Replays `collectCells`: the enumerated keys, or `null` when the library would scan instead. */
function enumerateCells(
  hash: SpatialHash<unknown>,
  min: readonly number[],
  max: readonly number[],
  cells: Map<string, HashEntryView[]>,
): string[] | null {
  const spacing = hash.cellSize;
  const low = [0, 1].map((axis) => Math.floor((min[axis] as number) / spacing));
  const high = [0, 1].map((axis) => Math.floor((max[axis] as number) / spacing));
  let total = 1;
  for (let axis = 0; axis < DIMENSIONS; axis++) {
    const lo = low[axis] as number;
    const hi = high[axis] as number;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || !Number.isSafeInteger(lo) || !Number.isSafeInteger(hi)) {
      return null;
    }
    const span = hi - lo + 1;
    if (span < 1 || !Number.isSafeInteger(span)) return null;
    total *= span;
    if (total > MAX_CELL_SCAN || !Number.isFinite(total)) return null;
  }
  // The library compares against its stored entry list (live plus not-yet-compacted deletions).
  const stored = (hash as unknown as { entries?: unknown[] }).entries;
  if (total > (Array.isArray(stored) ? stored.length : hash.size)) return null;
  const keys: string[] = [];
  for (let ix = low[0] as number; ix <= (high[0] as number); ix++) {
    for (let iy = low[1] as number; iy <= (high[1] as number); iy++) {
      keys.push(cellKey(ix, iy));
    }
  }
  return keys;
}

/** The bounding box of a Euclidean radius query, padded the way the library pads it. */
function radiusBounds(point: readonly number[], radius: number): { min: number[]; max: number[] } {
  return {
    min: [(point[0] as number) - radius, (point[1] as number) - radius],
    max: [(point[0] as number) + radius, (point[1] as number) + radius],
  };
}

/* -------------------------------------------------------------------------- */
/* Params                                                                      */
/* -------------------------------------------------------------------------- */

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: 'Q, 42, "note"',
  description: "Value stored with the point. JSON is parsed; plain text stays a string.",
};

const kParam = numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const radiusParam = numberParam("radius", "number", "Search radius under the index metric.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const spatialHash = defineStructure<SpatialHash<unknown>>({
  meta: {
    id: "spatial-hash",
    name: "SpatialHash",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Uniform grid that hashes each point into a fixed-size cell, so box and fixed-radius queries only touch the cells they overlap — but nearest neighbour is a linear scan. Best at fixed-radius neighbour queries over evenly spread, frequently moving 2-D/3-D points.",
    useCases:
      "Default choice for fixed-radius neighbour queries over roughly uniform, frequently moving points in 2-D or 3-D: collision broad-phase in games and physics engines, particle and boids simulations, SPH fluid neighbour lists. Set the cell size to about the query radius; updates are cheap hash-bucket edits and nothing ever rebalances. It loses to a kd-tree when density varies a lot (one cell size cannot suit both dense and sparse regions), when the query radius varies widely, and for nearest-neighbour search, which this implementation answers by scanning every point. It does not scale to high dimensions: the number of cells a query overlaps grows like 3^d, so it is useless for embedding vectors.",
    complexity: [
      { operation: "build", bound: "O(n·d)", note: "hash each point into its cell" },
      { operation: "insert", bound: "O(d) average", note: "append to one cell bucket" },
      { operation: "delete", bound: "O(d + bucket size)", note: "exact-coordinate map finds the entry, then identity removal from its cell bucket" },
      { operation: "box search", bound: "O(min(cells, n) + k) average", note: "enumerates the intersected cells; exact linear scan when they outnumber the stored entries or exceed 200 000" },
      { operation: "radius query (Euclidean)", bound: "O(min(cells, n) + k log k) average", note: "cells of the bounding box, exact distance filter, then sort by distance" },
      { operation: "radius query (custom metric)", bound: "O(n + k log k)", note: "no bounding box — exact linear scan" },
      { operation: "nearest / k-nearest", bound: "O(n log k)", note: "LINEAR for every metric — no cell distance bound" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order; cellSize is serialized too" },
      { operation: "validate", bound: "O(n)", note: "re-derives every cell key" },
    ],
    caveats: [
      "Nearest-neighbour search is a linear scan for EVERY metric: this implementation does no ring-by-ring cell search, so `nearest` never prunes. This is the structure's real limitation here, not a demo shortcut.",
      "Cell size is a tuning parameter: too small and radius/box queries enumerate huge numbers of cells; too large and every bucket degenerates into a linear scan. A sensible default is the typical query radius.",
      "The library gives up on a cell enumeration that would visit more cells than there are stored entries (the entry list, including not-yet-compacted deletions) or more than 200 000 cells, and falls back to an exact linear scan — results stay correct, the cost becomes O(n).",
      "Under a custom (non-Euclidean) metric, radius and nearest queries always scan linearly; only Euclidean radius queries get a cell bounding box.",
      "Clustered data unbalances the buckets, so the expected constant-time behaviour assumes roughly uniform density; a non-finite or non-positive cellSize is rejected by the constructor.",
    ],
    tags: ["spatial", "spatial hash", "grid", "box query", "collision detection", "point cloud"],
  },

  factory: {
    create: (ctx) => {
      const hash = new SpatialHash<unknown>({ dimensions: DIMENSIONS, cellSize: CELL_SIZE });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        hash.insert(point, label);
      }
      const min = [INITIAL_BOX[0], INITIAL_BOX[1]];
      const max = [INITIAL_BOX[2], INITIAL_BOX[3]];
      const results = hash.search({ min, max });
      const cells = cellsOf(hash) ?? new Map<string, HashEntryView[]>();
      const keys = enumerateCells(hash, min, max, cells);
      const entries = spatialEntries(hash);
      const hits: QueryHit[] = results.map((value) => {
        const match = entries.find((entry) => valueLabel(entry.value) === valueLabel(value));
        const center = [6.5, 6.5];
        return {
          value,
          distance: match ? euclideanDistance(center, match.point) : 0,
        };
      });
      rememberQuery(hash, {
        kind: "box",
        min,
        max,
        hits,
        visited: (keys ?? []).flatMap((key) =>
          (cells.get(key) ?? []).filter((entry) => entry.active).map((entry) => toXY(entry.point)),
        ),
      });
      return hash;
    },
    initialState:
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square, hashed into 2.5-wide cells; search([[4.5, 4.5], [8.5, 8.5]]) runs first so the grid shows its real per-cell counts and which cells a box query visits.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point and append it to that point's cell.",
      params: [pointParam("point", "Coordinates to insert."), valueParam],
      invoke: (hash, args) => {
        const result = hash.insert(arg(args, 0, "point"), arg(args, 1, "value"));
        rememberQuery(hash, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(point: Point, value?: T): boolean",
      doc: "Remove the oldest entry at a point (optionally only when its value matches) from its cell.",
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
      invoke: (hash, args) => {
        const result = hash.delete(arg(args, 0, "point"), optArg(args, 1));
        rememberQuery(hash, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Return up to k nearest values. A linear scan over every live entry — cells do not bound distance.",
      params: [pointParam("point", "Query point."), kParam],
      invoke: (hash, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = hash.nearest(point, k);
        rememberQuery(hash, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: spatialEntries(hash).map((entry) => toXY(entry.point)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point; enumerates the cells of the query's bounding box, then filters exactly.",
      params: [pointParam("point", "Centre of the radius query."), radiusParam],
      invoke: (hash, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = hash.range(point, radius);
        const cells = cellsOf(hash) ?? new Map<string, HashEntryView[]>();
        const bounds = radiusBounds(point, radius);
        const keys = enumerateCells(hash, bounds.min, bounds.max, cells);
        const visited = (keys ?? []).flatMap((key) =>
          (cells.get(key) ?? []).filter((entry) => entry.active).map((entry) => toXY(entry.point)),
        );
        rememberQuery(hash, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited,
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed axis-aligned box, in insertion order, by enumerating only the intersected cells.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (hash, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = hash.search({ min, max });
        const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const entries = spatialEntries(hash);
        const cells = cellsOf(hash) ?? new Map<string, HashEntryView[]>();
        const keys = enumerateCells(hash, min, max, cells);
        const hits: QueryHit[] = results.map((value) => {
          const match = entries.find((entry) => valueLabel(entry.value) === valueLabel(value));
          return {
            value,
            distance: match ? euclideanDistance(center, match.point) : distanceToBox(center, min, max),
          };
        });
        rememberQuery(hash, {
          kind: "box",
          min,
          max,
          hits,
          visited: (keys ?? []).flatMap((key) =>
            (cells.get(key) ?? []).filter((entry) => entry.active).map((entry) => toXY(entry.point)),
          ),
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents and re-index every point into its cell.",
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
      invoke: (hash, args) => {
        const entries = parseEntries(arg(args, 0, "points"), DIMENSIONS) as LabeledPoint[];
        const result = hash.build(entries);
        rememberQuery(hash, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries.",
      invoke: (hash) => hash.size,
      resultKind: "number",
    },
    {
      name: "dimensions",
      signature: "readonly dimensions: number",
      doc: "Fixed dimensionality every stored point must have.",
      invoke: (hash) => hash.dimensions,
      resultKind: "number",
    },
    {
      name: "cellSize",
      signature: "readonly cellSize: number",
      doc: "Edge length of every hash cell, fixed at construction (default 1, must be positive).",
      invoke: (hash) => hash.cellSize,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the index holds no entries.",
      invoke: (hash) => hash.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and every cell.",
      invoke: (hash) => {
        const result = hash.clear();
        rememberQuery(hash, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the live values in insertion order.",
      invoke: (hash) => hash.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: 'Emit a versioned JSON record with type "SpatialHash", including the cell size.',
      invoke: (hash) => hash.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check that every live entry appears exactly once, in the cell its coordinates hash to.",
      invoke: (hash) => hash.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (hash) => hash[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the hash before consuming it throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?: SpatialHashOptions): SpatialHash<T>",
      doc: "Validate a serialized hash and re-index it. The serialized cellSize must match any cellSize passed in options.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SpatialHash","version":1,"dimensions":2,"cellSize":2.5,"entries":[[[1,2],"A"]]}',
          description: "Serialized SpatialHash record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const hash = SpatialHash.deserialize(args[0]);
        rememberQuery(hash, undefined);
        return hash;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Cell grid + visited cells",
    note: "Real grid: every cell's count is the length of that cell's bucket in the live private `_cells`, and the cell bounds come from the instance's `cellSize`. Highlighted cells are the exact enumeration a box (or Euclidean radius) query performs; points the query examined are joined by the dashed line. Nearest queries are always a linear scan — the line then covers every live entry, because a cell supplies no distance bound. When the library would enumerate more cells than there are stored entries, it scans instead; the caption reports that fallback.",
    render(host, hash) {
      const entries = spatialEntries(hash);
      const cells = cellsOf(hash);
      const query = recallQuery(hash);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty spatial hash — insert a point or run build()");
        return;
      }
      if (cells === null) {
        renderSpatialEmpty(
          host,
          "spatial-hash internals are not reachable on this instance — cannot draw the real cell grid",
        );
        return;
      }
      if (hash.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D hashes; this index has ${hash.dimensions} dimensions`);
        return;
      }

      const spacing = hash.cellSize;
      const base = computeDomain(entries.map((entry) => toXY(entry.point)));
      const domain: Domain = {
        minX: Math.floor(base.minX / spacing) * spacing,
        maxX: Math.ceil(base.maxX / spacing) * spacing,
        minY: Math.floor(base.minY / spacing) * spacing,
        maxY: Math.ceil(base.maxY / spacing) * spacing,
      };

      let visitedCells: Set<string> | null = null;
      let fallback = false;
      if (query?.kind === "box") {
        visitedCells = new Set(enumerateCells(hash, query.min, query.max, cells) ?? []);
        fallback = visitedCells.size === 0;
      } else if (query?.kind === "radius") {
        const bounds = radiusBounds(query.point, query.radius);
        visitedCells = new Set(enumerateCells(hash, bounds.min, bounds.max, cells) ?? []);
        fallback = visitedCells.size === 0;
      }

      const visitedKeys = new Set((query?.visited ?? []).map((point) => `${point.x},${point.y}`));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      const linearScan = query?.kind === "nearest";
      const points: ScatterPoint[] = entries.map((entry) => {
        const { x, y } = toXY(entry.point);
        const label = valueLabel(entry.value);
        const tone = hitLabels.has(label)
          ? "good"
          : query === undefined || linearScan || visitedKeys.has(`${x},${y}`)
            ? "normal"
            : "dim";
        return { x, y, label, tone, title: `${label} · ${formatPoint(entry.point)}` };
      });

      const occupied = cells.size;
      const caption = [
        `spatial hash · cellSize ${spacing} · ${hash.size} point${hash.size === 1 ? "" : "s"} in ${occupied} cell${occupied === 1 ? "" : "s"}`,
        describeQuery(query),
        query?.kind === "nearest" ? "nearest = linear scan (no cell bound)" : "",
        fallback ? "enumeration exceeded the index — the library scanned linearly instead" : "",
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, { points, domain, caption, minWidth: 620 });

      // Every grid cell in view, with its real bucket count.
      const x0 = Math.round(domain.minX / spacing);
      const x1 = Math.round(domain.maxX / spacing);
      const y0 = Math.round(domain.minY / spacing);
      const y1 = Math.round(domain.maxY / spacing);
      const gridCells = [];
      for (let ix = x0; ix < x1; ix++) {
        for (let iy = y0; iy < y1; iy++) {
          const key = cellKey(ix, iy);
          const count = cells.get(key)?.filter((entry) => entry.active).length ?? 0;
          const visited = visitedCells?.has(key) ?? false;
          gridCells.push({
            x0: ix * spacing,
            y0: iy * spacing,
            x1: (ix + 1) * spacing,
            y1: (iy + 1) * spacing,
            count,
            label: count > 0 ? String(count) : undefined,
            tone: visited ? ("hot" as const) : count === 0 ? ("dim" as const) : ("normal" as const),
          });
        }
      }
      drawGrid(chart, gridCells);

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"} · ${visitedCells?.size ?? 0} cell${(visitedCells?.size ?? 0) === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "radius") {
        drawCircles(chart, [
          {
            ...toXY(query.point),
            r: query.radius,
            label: `query r=${query.radius}`,
            tone: "hot",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }

      if (query !== undefined && query.visited.length > 1) {
        drawPolyline(chart, {
          points: query.visited,
          tone: "hot",
          opacity: 0.4,
          label: linearScan ? "linear scan order" : "entries examined in visited cells",
        });
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "hash cell (count = bucket size)", color: theme.nodeStroke, shape: "square" },
        { label: "cell a box/radius query visits", color: theme.hot, shape: "square" },
        { label: "sequential scan (nearest is linear)", color: theme.hot, shape: "dashed" },
        { label: "returned point", color: theme.good, shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (hash) => {
    const cells = cellsOf(hash);
    const query = recallQuery(hash);
    const occupied = cells?.size ?? 0;
    const load = occupied === 0 ? 0 : hash.size / occupied;
    return [
      { label: "size", value: String(hash.size) },
      { label: "dimensions", value: String(hash.dimensions) },
      { label: "metric", value: hash.metric === euclideanDistance ? "Euclidean" : "custom" },
      { label: "cell size", value: String(hash.cellSize) },
      { label: "occupied cells", value: String(occupied), hint: `${load.toFixed(2)} entries per occupied cell` },
      { label: "nearest", value: "linear scan", hint: "cells give no distance bound — this is structural" },
      { label: "last query", value: describeQuery(query), hint: `${query?.visited.length ?? 0} entries examined` },
    ];
  },
});
