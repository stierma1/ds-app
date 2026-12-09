/**
 * PHASE 6 — TrapezoidalMap adapter.
 *
 * `buildTrapezoidalMap(segments, options)` is a free function, not a class: the returned object
 * IS the structure. The adapter exposes the builder as a static and the map's own methods as
 * cards.
 *
 * The drawing reads the live slab decomposition (`_segments`-equivalent fields `segments`, `xs`
 * and `slabs` are TypeScript-`private`, still reachable at runtime): every trapezoid is a real
 * vertical interval of a real slab, not a reconstruction. If those fields disappear the view says
 * so instead of inventing a decomposition.
 */
import { buildTrapezoidalMap } from "@ds/pslg/index.ts";
import type { SegmentId, TrapezoidalMap, TrapezoidalMapLocation } from "@ds/pslg/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import { haloText, round, svgEl, theme } from "../../viz/index.ts";
import {
  computeDomain,
  createSpatialChart,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { Domain, Pt, SpatialChart } from "../spatial/spatial-viz.ts";

/* -------------------------------------------------------------------------- */
/* Access to the live slab decomposition                                       */
/* -------------------------------------------------------------------------- */

interface SegmentView {
  a: [number, number];
  b: [number, number];
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  vertical: boolean;
}

interface SlabView {
  x0: number;
  x1: number;
  spanning: number[];
  base: number;
}

interface MapInternals {
  segments: SegmentView[];
  xs: number[];
  slabs: SlabView[];
}

function internalsOf(map: TrapezoidalMap): MapInternals | null {
  const view = map as unknown as Partial<MapInternals>;
  if (!Array.isArray(view.segments) || !Array.isArray(view.xs) || !Array.isArray(view.slabs)) {
    return null;
  }
  return { segments: view.segments, xs: view.xs, slabs: view.slabs };
}

/** y at x on a non-vertical segment (slab interiors never contain a vertical segment). */
function yAt(segment: SegmentView, x: number): number {
  const [ax, ay] = segment.a;
  const [bx, by] = segment.b;
  if (bx === ax) return Math.max(ay, by);
  const t = (x - ax) / (bx - ax);
  return ay + (by - ay) * t;
}

/* -------------------------------------------------------------------------- */
/* Last-locate memory                                                          */
/* -------------------------------------------------------------------------- */

interface LastLocate {
  point: Pt;
  location: TrapezoidalMapLocation;
}

const lastLocates = new WeakMap<object, LastLocate>();

/* -------------------------------------------------------------------------- */
/* Seeded segments                                                             */
/* -------------------------------------------------------------------------- */

/**
 * Five non-crossing segments sharing two endpoints plus one vertical segment, so the sweep
 * produces several slabs with different orders and a locate() has something to point at.
 */
const SEED_SEGMENTS: Array<[[number, number], [number, number]]> = [
  [[1, 2], [4, 5]],
  [[4, 5], [7, 3]],
  [[7, 3], [9, 6]],
  [[2, 7], [6, 7]],
  [[7, 0.5], [7, 3]],
];

/* -------------------------------------------------------------------------- */
/* Parsing                                                                     */
/* -------------------------------------------------------------------------- */

function parsePoint(value: unknown, name: string): [number, number] {
  if (Array.isArray(value) && value.length === 2) {
    const x = Number(value[0]);
    const y = Number(value[1]);
    if (Number.isFinite(x) && Number.isFinite(y)) return [x, y];
  }
  throw new TypeError(`${name} must be a [x, y] pair`);
}

function parseSegments(raw: unknown): Array<[[number, number], [number, number]]> {
  const text = String(raw).trim();
  let value: unknown = text;
  if (text.startsWith("[") || text.startsWith("{")) {
    try {
      value = JSON.parse(text);
    } catch {
      throw new TypeError('segments must be JSON like [[[1, 2], [4, 5]], [[7, 0], [7, 3]]]');
    }
  }
  if (!Array.isArray(value)) {
    throw new TypeError('segments must be JSON like [[[1, 2], [4, 5]], [[7, 0], [7, 3]]]');
  }
  return value.map((pair, index) => {
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError(`segments[${index}] must be a [point, point] pair`);
    }
    return [
      parsePoint(pair[0], `segments[${index}][0]`),
      parsePoint(pair[1], `segments[${index}][1]`),
    ];
  });
}

const segmentsParam: ParamDescriptor = {
  name: "segments",
  type: "Array<[Point, Point]>",
  required: true,
  kind: "string",
  placeholder: '[[[1, 2], [4, 5]], [[7, 0], [7, 3]]]',
  description: "JSON array of [point, point] pairs; segments may share endpoints but must not cross or overlap.",
  parse: (raw) => parseSegments(raw),
};

const pointParam: ParamDescriptor = {
  name: "point",
  type: "Point (x, y)",
  required: true,
  kind: "string",
  placeholder: "[4, 4]",
  description: "Query point.",
  parse: (raw) => {
    const text = String(raw).trim();
    let value: unknown = text.split(/[,\s]+/).filter((part) => part.length > 0).map(Number);
    if (text.startsWith("[") || text.startsWith("{")) {
      try {
        value = JSON.parse(text);
      } catch {
        throw new TypeError("point must be [x, y], {\"x\": 4, \"y\": 4} or 4, 4");
      }
    }
    if (typeof value === "object" && value !== null && !Array.isArray(value)) {
      const record = value as { x?: unknown; y?: unknown };
      value = [Number(record.x), Number(record.y)];
    }
    if (!Array.isArray(value) || value.length !== 2) {
      throw new TypeError("point must be [x, y], {\"x\": 4, \"y\": 4} or 4, 4");
    }
    const x = Number(value[0]);
    const y = Number(value[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new TypeError("point coordinates must be finite numbers");
    }
    return [x, y];
  },
};

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

const TRAPEZOID_TINTS: readonly string[] = [theme.accent, theme.good, theme.hot, "#9b8cff", "#2dd4bf"];

function trapezoidQuad(
  slab: SlabView,
  index: number,
  internals: MapInternals,
  domain: Domain,
): Array<[number, number]> {
  const below = slab.spanning[index - 1];
  const above = slab.spanning[index];
  const at = (segmentId: number | undefined, side: "low" | "high"): number => {
    if (segmentId === undefined) return side === "low" ? domain.minY : domain.maxY;
    const segment = internals.segments[segmentId] as SegmentView;
    return yAt(segment, side === "low" ? slab.x0 : slab.x1);
  };
  return [
    [slab.x0, at(below, "low")],
    [slab.x1, at(below, "high")],
    [slab.x1, at(above, "high")],
    [slab.x0, at(above, "low")],
  ];
}

function drawTrapezoid(chart: SpatialChart, quad: Array<[number, number]>, tint: string, opacity: number, dashed: boolean): void {
  const d = quad
    .map(([x, y], index) => `${index === 0 ? "M" : "L"}${round(chart.toX(x))},${round(chart.toY(y))}`)
    .join(" ");
  chart.layer("grid").append(
    svgEl("path", {
      d: `${d} Z`,
      fill: tint,
      "fill-opacity": opacity,
      stroke: tint,
      "stroke-opacity": 0.55,
      "stroke-width": 1,
      "stroke-dasharray": dashed ? "3 4" : undefined,
    }),
  );
}

function renderMap(host: HTMLElement, map: TrapezoidalMap): void {
  const internals = internalsOf(map);
  if (internals === null) {
    renderSpatialEmpty(
      host,
      "trapezoidal-map internals (segments/xs/slabs) are not reachable on this instance — cannot draw the real decomposition",
    );
    return;
  }
  if (internals.segments.length === 0) {
    renderSpatialEmpty(host, "empty trapezoidal map — build one from a segment list");
    return;
  }

  const points: Pt[] = [];
  for (const segment of internals.segments) {
    points.push({ x: segment.a[0], y: segment.a[1] }, { x: segment.b[0], y: segment.b[1] });
  }
  const domain = computeDomain(points, { padFraction: 0.12 });
  const padded: Domain = {
    minX: domain.minX,
    maxX: domain.maxX,
    minY: domain.minY - 0.4,
    maxY: domain.maxY + 0.4,
  };
  const last = lastLocates.get(map);
  const chart = createSpatialChart(host, {
    points,
    domain: padded,
    caption:
      `slab decomposition · ${map.segmentCount} segment${map.segmentCount === 1 ? "" : "s"} · ` +
      `${map.trapezoidCount} trapezoid${map.trapezoidCount === 1 ? "" : "s"} · ` +
      `${internals.slabs.length} slab${internals.slabs.length === 1 ? "" : "s"}` +
      (last === undefined
        ? " · no locate yet"
        : ` · locate(${last.point.x}, ${last.point.y}) → t${last.location.trapezoid}`),
    minWidth: 560,
  });

  // Slab boundaries (the vertical extensions of the decomposition).
  for (const slab of internals.slabs) {
    chart.layer("grid").append(
      svgEl("line", {
        x1: round(chart.toX(slab.x0)),
        y1: round(chart.toY(padded.minY)),
        x2: round(chart.toX(slab.x0)),
        y2: round(chart.toY(padded.maxY)),
        stroke: theme.faint,
        "stroke-opacity": 0.35,
        "stroke-dasharray": "2 5",
      }),
    );
  }

  // Real trapezoids, one per vertical interval of each slab.
  for (const [slabIndex, slab] of internals.slabs.entries()) {
    const intervals = slab.spanning.length + 1;
    for (let index = 0; index < intervals; index++) {
      const id = slab.base + index + 1;
      const highlighted = last?.location.trapezoid === id;
      const tint = highlighted ? theme.hot : (TRAPEZOID_TINTS[slabIndex % TRAPEZOID_TINTS.length] as string);
      const quad = trapezoidQuad(slab, index, internals, padded);
      drawTrapezoid(chart, quad, tint, highlighted ? 0.34 : 0.07, !highlighted);
      if (highlighted) {
        const centerX = (quad[0][0] + quad[1][0]) / 2;
        const centerY = (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]) / 4;
        chart.layer("cells").append(
          haloText(chart.toX(centerX), chart.toY(centerY), `t${id}`, {
            size: 11,
            fill: theme.hot,
            mono: true,
            weight: 700,
          }),
        );
      }
    }
  }

  // Input segments, with the located above/below pair picked out.
  const locatedAbove = last?.location.above;
  const locatedBelow = last?.location.below;
  for (const [index, segment] of internals.segments.entries()) {
    const highlighted = index === locatedAbove || index === locatedBelow;
    chart.layer("partition").append(
      svgEl("line", {
        x1: round(chart.toX(segment.a[0])),
        y1: round(chart.toY(segment.a[1])),
        x2: round(chart.toX(segment.b[0])),
        y2: round(chart.toY(segment.b[1])),
        stroke: highlighted ? theme.hot : theme.accent,
        "stroke-width": highlighted ? 3 : 2,
      }),
    );
    const labelX = (segment.a[0] + segment.b[0]) / 2;
    const labelY = (segment.a[1] + segment.b[1]) / 2;
    chart.layer("cells").append(
      haloText(chart.toX(labelX), chart.toY(labelY) - 8, `s${index}`, {
        size: 9,
        fill: highlighted ? theme.hot : theme.muted,
        mono: true,
        weight: 600,
      }),
    );
  }

  // The located point.
  if (last !== undefined) {
    chart.layer("query").append(
      svgEl("circle", {
        cx: round(chart.toX(last.point.x)),
        cy: round(chart.toY(last.point.y)),
        r: 5,
        fill: theme.hot,
        "fill-opacity": 0.95,
      }),
    );
    chart.layer("query").append(
      haloText(chart.toX(last.point.x) + 8, chart.toY(last.point.y) - 8, "q", {
        size: 10,
        fill: theme.hot,
        weight: 700,
      }),
    );
  }

  chart.legend([
    { label: "input segment", color: theme.accent, shape: "line" },
    { label: "slab boundary", color: theme.faint, shape: "dashed" },
    { label: "trapezoid (one per vertical interval)", color: theme.good, shape: "dot" },
    { label: "located trapezoid", color: theme.hot, shape: "dot" },
  ]);
}

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

function formatLocation(location: TrapezoidalMapLocation): string {
  const above = location.above === undefined ? "none" : `s${location.above}`;
  const below = location.below === undefined ? "none" : `s${location.below}`;
  return `trapezoid t${location.trapezoid} · above ${above} · below ${below}`;
}

const statics: readonly StaticMethodDescriptor[] = [
  {
    name: "buildTrapezoidalMap",
    signature: "buildTrapezoidalMap(segments: [Point, Point][], options?): TrapezoidalMap",
    doc: "Build a slab point-location map over non-crossing segments; the returned object is the structure.",
    params: [
      segmentsParam,
      {
        name: "rng",
        type: "number",
        required: false,
        kind: "integer",
        placeholder: "(optional)",
        description: "Optional reproducibility seed accepted for interface compatibility.",
      },
    ],
    invoke: (args) => {
      const segments = arg<Array<[[number, number], [number, number]]>>(args, 0, "segments");
      const rng = args[1] === undefined ? undefined : Number(args[1]);
      const map = buildTrapezoidalMap(segments, rng === undefined ? undefined : { rng });
      lastLocates.delete(map);
      return map;
    },
    returnsInstance: true,
  },
];

export const trapezoidalMap = defineStructure<TrapezoidalMap>({
  meta: {
    id: "trapezoidal-map",
    name: "TrapezoidalMap",
    module: "pslg",
    phase: 6,
    family: "Slab point location",
    summary:
      "A static point-location index over non-crossing segments, built as a vertical-slab decomposition: locate(point) reports the segments directly above and below the point and the id of the trapezoid between them.",
    useCases:
      "Niche, and mainly a teaching structure: this is the simple slab method (split the plane at every endpoint x, keep each slab's segments in vertical order), not the randomized incremental trapezoidal map of Seidel / Mulmuley with its O(n log n) expected build, O(n) space and O(log n) expected queries. Slabs give O(log n) queries but O(n²) worst-case build time and space, which is fine for a few thousand segments and painful beyond that. Use it when you have many point queries against a fixed set of non-crossing segments (hit-testing, classifying points against walls or map boundaries) and n is modest. For large or changing inputs use a randomized trapezoidal map or a triangulation-based locator, a bucketing grid / R-tree over the segments for practical hit-testing, or PlanarGraph when you need faces rather than just the segments above and below.",
    complexity: [
      { operation: "buildTrapezoidalMap", bound: "O(n²) time and space worst case", note: "O(n²) crossing check, then one left-to-right sweep over the O(n) slabs keeping each slab's segments in vertical order" },
      { operation: "locate", bound: "O(log n) typical, O(n) on a slab boundary", note: "binary search over slabs, then over the slab's vertical order; boundary or near-segment queries use a direct scan" },
      { operation: "segmentCount / trapezoidCount", bound: "O(1)" },
      { operation: "validate", bound: "O(n²)", note: "re-checks every segment pair and the per-slab vertical order" },
    ],
    caveats: [
      "Input segments must not cross and must not overlap collinearly, and must have positive length — each throws RangeError. Shared endpoints and vertical segments are allowed.",
      "The structure is static: there is no insert/delete, so a changing segment set means rebuilding the map.",
      "locate() falls back to a linear scan when the query x lies on a slab boundary or within tolerance of a segment, so worst-case single queries are O(n).",
      "Stacked long segments put Θ(n) segments into every slab, so the slab table (and trapezoidCount) can be quadratic.",
      "The `rng` option is validated and accepted for interface compatibility only; the construction is deterministic.",
      "The trapezoid ids are slab-relative (base + interval index + 1); they are stable for a built map but not comparable across rebuilds.",
    ],
    tags: ["trapezoidal", "point location", "slab", "planar", "sweep", "gis", "segments"],
    state: "plain",
  },
  factory: {
    create() {
      return buildTrapezoidalMap(SEED_SEGMENTS.map(([a, b]) => [[...a] as [number, number], [...b] as [number, number]]));
    },
    initialState:
      "Five non-crossing segments (two sharing the endpoint (4, 5), two sharing (7, 3), plus a vertical segment) chosen so the sweep produces several slabs with different vertical orders.",
  },
  methods: [
    {
      name: "locate",
      signature: "locate(point: Point): { above, below, trapezoid }",
      doc: "Report the trapezoid containing a point and the segments directly above and below it.",
      params: [pointParam],
      invoke: (map, args) => {
        const point = arg<[number, number]>(args, 0, "point");
        const location = map.locate(point);
        lastLocates.set(map, { point: { x: point[0], y: point[1] }, location });
        return location;
      },
      formatResult: (value) => formatLocation(value as TrapezoidalMapLocation),
      resultKind: "json",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check that the slab table partitions the plane consistently and every segment is represented.",
      invoke: (map) => map.validate(),
    },
    {
      name: "segmentCount",
      signature: "readonly segmentCount: number",
      doc: "Number of input segments.",
      invoke: (map) => map.segmentCount,
      resultKind: "number",
    },
    {
      name: "trapezoidCount",
      signature: "readonly trapezoidCount: number",
      doc: "Total number of trapezoids (vertical intervals) across all slabs, including the unbounded region.",
      invoke: (map) => map.trapezoidCount,
      resultKind: "number",
    },
  ],
  statics,
  visualizer: {
    view: "Slab decomposition",
    note: "Real decomposition: slabs, their vertical orders and the located interval are read from the live `slabs` records (each slab's `base` numbers its intervals), so every drawn trapezoid corresponds to an id locate() can return. Slab boundaries are the vertical extensions; unbounded intervals are clipped to the viewport.",
    render(host, map) {
      renderMap(host, map);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (map) => {
    const internals = internalsOf(map);
    const last = lastLocates.get(map);
    return [
      { label: "segments", value: String(map.segmentCount) },
      { label: "trapezoids", value: String(map.trapezoidCount) },
      { label: "slabs", value: internals === null ? "not reachable" : String(internals.slabs.length) },
      {
        label: "last locate",
        value: last === undefined ? "none yet" : formatLocation(last.location),
        hint: last === undefined ? "locate() highlights the trapezoid it lands in" : `query (${last.point.x}, ${last.point.y})`,
      },
    ];
  },
});
