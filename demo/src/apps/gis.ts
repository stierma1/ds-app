/**
 * A7 — GIS workbench.
 *
 * Drives the real `GisSolver` through its public surface only: named feature layers (points,
 * polygons and lines), exact `featuresAt` / `nearest` / `within` / `searchAll` queries, polygon
 * `overlay`, geohash / Hilbert tile keys, a TIN `Terrain` and a raster `Dem` with contours.
 * Feature drawing, the query crosshair, the radius circle and the tile grid are hand-projected
 * onto a plain 2-D plane (x 0..100, y 0..80, y up); every answer, count, key, elevation, slope,
 * contour and overlay face comes from the solver. Projections are out of scope for the library,
 * and R-tree/STR node internals are private, so the map draws layer features from
 * `layer.toArray()` rather than pretending to show index nodes.
 */
import {
  GisSolver,
  geohashDecode,
  geometryBounds,
  hilbertCellBounds,
} from "@ds/applications/gis/index.ts";
import type {
  Bounds2D,
  ContourLine,
  Feature,
  FeatureGeometry,
  LayerFeature,
  LayerNearest,
  OverlayResult,
  Point2D,
  SlopeAspect,
} from "@ds/applications/gis/index.ts";
import {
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
  LegendItem,
  StageHandle,
  Ticker,
  Tone,
} from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Map constants                                                               */
/* -------------------------------------------------------------------------- */

const WORLD: Bounds2D = { min: [0, 0], max: [100, 80] };
const WORLD_W = WORLD.max[0] - WORLD.min[0];
const WORLD_H = WORLD.max[1] - WORLD.min[1];
const STAGE_W = 840;
const STAGE_H = 684;
const STAGE_PADDING = 30;
const GRID_STEP = 10;
const HILBERT_BITS = 3;
const GEOHASH_PRECISION = 2;
const PROBE_TICK_MS = 600;
const RADIUS_MAX = 40;

const CLIP_ID = "gis-a7-world-clip";

/* -------------------------------------------------------------------------- */
/* Scenario data                                                               */
/* -------------------------------------------------------------------------- */

interface LayerStyle {
  readonly color: string;
  readonly dash: string;
}

const LAYER_STYLES: Readonly<Record<string, LayerStyle>> = {
  poi: { color: "#4cc2ff", dash: "" },
  parks: { color: "#5ad48a", dash: "" },
  districts: { color: "#b18cff", dash: "" },
  roads: { color: "#ffb454", dash: "7 3" },
  rivers: { color: "#3d9bff", dash: "" },
  ports: { color: "#ff8a65", dash: "" },
  stations: { color: "#ff7676", dash: "" },
  trails: { color: "#9be15d", dash: "3 3" },
  zones: { color: "#c792ea", dash: "" },
  land: { color: "#7fb069", dash: "" },
  ferry: { color: "#e6edf3", dash: "2 4" },
};

const FALLBACK_COLORS: readonly string[] = [
  "#4cc2ff",
  "#5ad48a",
  "#b18cff",
  "#ffb454",
  "#ff7676",
  "#e879f9",
  "#38bdf8",
  "#a3e635",
];

function styleForLayer(name: string, index = 0): LayerStyle {
  return (
    LAYER_STYLES[name] ?? {
      color: FALLBACK_COLORS[index % FALLBACK_COLORS.length] ?? theme.accent,
      dash: "",
    }
  );
}

interface FeatureSpec {
  readonly id: string;
  readonly geometry: FeatureGeometry;
  readonly properties: Record<string, unknown>;
}

interface LayerSpec {
  readonly name: string;
  readonly features: readonly FeatureSpec[];
}

interface DemSpec {
  readonly width: number;
  readonly height: number;
  readonly cellSize: number;
  readonly origin: Point2D;
  readonly data: readonly number[];
  readonly tolerance: number;
}

interface TerrainSpec {
  readonly samples: readonly (readonly [number, number, number])[];
  readonly contourInterval: number;
  readonly dem?: DemSpec;
  readonly demContourLevels?: readonly number[];
}

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly layers: readonly LayerSpec[];
  readonly overlay: { readonly layerA: string; readonly layerB: string } | null;
  readonly terrain: TerrainSpec | null;
  readonly initialQuery: Point2D;
  readonly radius: number;
}

function featurePoint(
  id: string,
  x: number,
  y: number,
  name: string,
  kind?: string,
): FeatureSpec {
  return {
    id,
    geometry: { type: "Point", coordinates: [x, y] },
    properties: kind === undefined ? { name } : { name, kind },
  };
}

function featureLine(
  id: string,
  coordinates: readonly Point2D[],
  name: string,
): FeatureSpec {
  return {
    id,
    geometry: { type: "LineString", coordinates },
    properties: { name },
  };
}

function featurePolygon(id: string, ring: readonly Point2D[], name: string): FeatureSpec {
  return {
    id,
    geometry: { type: "Polygon", coordinates: [ring] },
    properties: { name },
  };
}

function featureRect(
  id: string,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  name: string,
): FeatureSpec {
  return featurePolygon(
    id,
    [
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
      [x0, y0],
    ],
    name,
  );
}

/** Smooth synthetic height field used by the terrain and raster-DEM presets. */
function terrainHeight(x: number, y: number): number {
  const peak = 45 * Math.exp(-((x - 55) ** 2 + (y - 45) ** 2) / (2 * 22 * 22));
  const knoll = 8 * Math.exp(-((x - 18) ** 2 + (y - 20) ** 2) / (2 * 14 * 14));
  return Math.round((20 + peak + knoll) * 1000) / 1000;
}

function makeTerrain(): TerrainSpec {
  const samples: Array<[number, number, number]> = [];
  for (let j = 0; j <= 6; j += 1) {
    for (let i = 0; i <= 8; i += 1) {
      const x = (i / 8) * WORLD_W;
      const y = (j / 6) * WORLD_H;
      samples.push([x, y, terrainHeight(x, y)]);
    }
  }
  const width = 20;
  const height = 16;
  const cellSize = WORLD_W / width;
  const data: number[] = [];
  for (let row = 0; row < height; row += 1) {
    for (let col = 0; col < width; col += 1) {
      data.push(terrainHeight((col + 0.5) * cellSize, (row + 0.5) * cellSize));
    }
  }
  return {
    samples,
    contourInterval: 10,
    dem: {
      width,
      height,
      cellSize,
      origin: [0, 0],
      data,
      tolerance: 1.5,
    },
    demContourLevels: [30, 50],
  };
}

const PRESETS: readonly Preset[] = [
  {
    id: "city",
    label: "City centre",
    description:
      "9 POI points, 3 parks, 2 districts and 4 roads. Parks and districts are both polygon layers, so Overlay A × B joins their attributes. Click inside the park/district overlap to see several features at one point; the blue radius circle lists everything within the slider distance.",
    layers: [
      {
        name: "parks",
        features: [
          featureRect("park-1", 8, 8, 38, 30, "Riverside Park"),
          featurePolygon(
            "park-2",
            [
              [42, 12],
              [68, 12],
              [68, 34],
              [58, 34],
              [58, 24],
              [42, 24],
              [42, 12],
            ],
            "Market Green",
          ),
          featureRect("park-3", 70, 50, 95, 74, "East Commons"),
        ],
      },
      {
        name: "districts",
        features: [
          featureRect("dist-1", 5, 5, 50, 40, "Old Town"),
          featurePolygon(
            "dist-2",
            [
              [55, 45],
              [96, 45],
              [96, 76],
              [55, 76],
              [55, 45],
            ],
            "North Quarter",
          ),
        ],
      },
      {
        name: "roads",
        features: [
          featureLine(
            "road-1",
            [
              [0, 42],
              [100, 42],
            ],
            "Cross Street",
          ),
          featureLine(
            "road-2",
            [
              [52, 0],
              [52, 80],
            ],
            "Market Avenue",
          ),
          featureLine(
            "road-3",
            [
              [0, 76],
              [100, 76],
            ],
            "Ridge Road",
          ),
          featureLine(
            "road-4",
            [
              [0, 12],
              [100, 12],
            ],
            "Quay Road",
          ),
        ],
      },
      {
        name: "poi",
        features: [
          featurePoint("poi-1", 18, 22, "Old Mill Café", "cafe"),
          featurePoint("poi-2", 34, 58, "Library", "civic"),
          featurePoint("poi-3", 62, 26, "Market Hall", "market"),
          featurePoint("poi-4", 48, 67, "City Museum", "culture"),
          featurePoint("poi-5", 82, 55, "Harbour Kiosk", "cafe"),
          featurePoint("poi-6", 73, 38, "Granary", "market"),
          featurePoint("poi-7", 26, 66, "Observatory", "science"),
          featurePoint("poi-8", 91, 18, "Lighthouse", "landmark"),
          featurePoint("poi-9", 12, 44, "Botanic Gate", "landmark"),
        ],
      },
    ],
    overlay: { layerA: "parks", layerB: "districts" },
    terrain: null,
    initialQuery: [30, 18],
    radius: 14,
  },
  {
    id: "rivers",
    label: "Rivers & roads",
    description:
      "Three river polygons, four districts, five roads and six port points. Try Overlay A × B on rivers × districts to split the flood plain by municipal district, or click the river bank for nearest / within results.",
    layers: [
      {
        name: "rivers",
        features: [
          featurePolygon(
            "river-1",
            [
              [22, 0],
              [30, 0],
              [34, 22],
              [40, 45],
              [44, 68],
              [36, 68],
              [33, 45],
              [27, 22],
              [22, 0],
            ],
            "Bramble River",
          ),
          featurePolygon(
            "river-2",
            [
              [0, 48],
              [0, 56],
              [32, 54],
              [40, 46],
              [40, 40],
              [32, 48],
              [0, 48],
            ],
            "Mill Creek",
          ),
          featurePolygon(
            "river-3",
            [
              [70, 12],
              [86, 10],
              [90, 20],
              [82, 26],
              [70, 22],
              [70, 12],
            ],
            "Kestrel Pond",
          ),
        ],
      },
      {
        name: "districts",
        features: [
          featureRect("east-bank", 36, 5, 66, 70, "East Bank"),
          featureRect("west-bank", 5, 5, 30, 45, "West Bank"),
          featureRect("northfields", 40, 55, 95, 78, "Northfields"),
          featureRect("quayside", 55, 5, 95, 35, "Quayside"),
        ],
      },
      {
        name: "roads",
        features: [
          featureLine(
            "ferry-road",
            [
              [0, 44],
              [100, 44],
            ],
            "Ferry Road",
          ),
          featureLine(
            "bridge-street",
            [
              [38, 0],
              [38, 80],
            ],
            "Bridge Street",
          ),
          featureLine(
            "north-road",
            [
              [0, 72],
              [100, 72],
            ],
            "North Road",
          ),
          featureLine(
            "quay-lane",
            [
              [0, 8],
              [100, 8],
            ],
            "Quay Lane",
          ),
          featureLine(
            "pond-path",
            [
              [64, 30],
              [94, 30],
              [94, 6],
            ],
            "Pond Path",
          ),
        ],
      },
      {
        name: "ports",
        features: [
          featurePoint("port-1", 26, 6, "West Dock"),
          featurePoint("port-2", 38, 30, "Bridge Pier"),
          featurePoint("port-3", 42, 62, "North Landing"),
          featurePoint("port-4", 64, 60, "Mill Mooring"),
          featurePoint("port-5", 92, 18, "Kestrel Quay"),
          featurePoint("port-6", 74, 14, "Pond Slip"),
        ],
      },
    ],
    overlay: { layerA: "rivers", layerB: "districts" },
    terrain: null,
    initialQuery: [36, 40],
    radius: 12,
  },
  {
    id: "terrain",
    label: "Terrain survey",
    description:
      "A 63-sample TIN and a 20×16 raster DEM share one height field. The heat grid is DEM cells, gold lines are TIN contours (interval 10) and red dashed lines are DEM contours at levels 30 and 50. Click the hill for elevationAt, slopeAt, aspect and demElevationAt values; stations and trails sit on top as ordinary features.",
    layers: [
      {
        name: "zones",
        features: [
          featureRect("zone-1", 30, 20, 80, 65, "Survey Plot A"),
          featurePolygon(
            "zone-2",
            [
              [5, 5],
              [40, 5],
              [40, 30],
              [30, 30],
              [30, 45],
              [5, 45],
              [5, 5],
            ],
            "Lowland Reserve",
          ),
        ],
      },
      {
        name: "trails",
        features: [
          featureLine(
            "trail-1",
            [
              [0, 20],
              [25, 28],
              [50, 36],
              [72, 58],
              [100, 70],
            ],
            "Ridge Trail",
          ),
          featureLine(
            "trail-2",
            [
              [20, 0],
              [30, 20],
              [48, 40],
              [55, 70],
            ],
            "Summit Spur",
          ),
          featureLine(
            "trail-3",
            [
              [80, 0],
              [70, 22],
              [62, 40],
            ],
            "Creek Track",
          ),
        ],
      },
      {
        name: "stations",
        features: [
          featurePoint("station-1", 12, 12, "West Gate"),
          featurePoint("station-2", 26, 30, "Mid Slopes"),
          featurePoint("station-3", 42, 26, "Creek Station"),
          featurePoint("station-4", 55, 45, "Summit Marker"),
          featurePoint("station-5", 68, 32, "East Ridge"),
          featurePoint("station-6", 82, 22, "Creek Mouth"),
          featurePoint("station-7", 88, 66, "North Glade"),
        ],
      },
    ],
    overlay: null,
    terrain: makeTerrain(),
    initialQuery: [44, 34],
    radius: 14,
  },
  {
    id: "coast",
    label: "Coastline",
    description:
      "A mainland polygon and two islands share the land layer; two municipal zones overlap them. Ports and ferry routes are ordinary point and line layers. Use Overlay A × B on land × zones to see coastal land split into administrative zones.",
    layers: [
      {
        name: "land",
        features: [
          featurePolygon(
            "mainland",
            [
              [0, 45],
              [28, 48],
              [42, 55],
              [55, 60],
              [65, 70],
              [70, 80],
              [0, 80],
              [0, 45],
            ],
            "Mainland",
          ),
          featurePolygon(
            "north-island",
            [
              [72, 30],
              [84, 32],
              [88, 42],
              [78, 46],
              [70, 40],
              [72, 30],
            ],
            "North Island",
          ),
          featurePolygon(
            "south-islet",
            [
              [18, 18],
              [30, 16],
              [34, 24],
              [24, 28],
              [16, 24],
              [18, 18],
            ],
            "South Islet",
          ),
        ],
      },
      {
        name: "zones",
        features: [
          featureRect("north-zone", 0, 50, 60, 80, "North Zone"),
          featureRect("outer-zone", 55, 15, 95, 48, "Outer Zone"),
        ],
      },
      {
        name: "ferry",
        features: [
          featureLine(
            "ferry-1",
            [
              [10, 50],
              [40, 58],
              [62, 72],
            ],
            "North Ferry",
          ),
          featureLine(
            "ferry-2",
            [
              [62, 72],
              [74, 42],
            ],
            "Island Shuttle",
          ),
          featureLine(
            "ferry-3",
            [
              [25, 24],
              [74, 42],
            ],
            "South Crossing",
          ),
        ],
      },
      {
        name: "ports",
        features: [
          featurePoint("port-1", 10, 50, "West Dock", "port"),
          featurePoint("port-2", 40, 58, "North Landing", "port"),
          featurePoint("port-3", 62, 72, "Cape Harbour", "port"),
          featurePoint("port-4", 75, 43, "Island Quay", "port"),
          featurePoint("port-5", 25, 24, "Islet Pier", "port"),
          featurePoint("port-6", 88, 58, "Lighthouse Point", "landmark"),
        ],
      },
    ],
    overlay: { layerA: "land", layerB: "zones" },
    terrain: null,
    initialQuery: [30, 55],
    radius: 12,
  },
];

/* -------------------------------------------------------------------------- */
/* Workbench state types                                                       */
/* -------------------------------------------------------------------------- */

type TileMode = "none" | "geohash" | "hilbert";
type InspectorMode = "query" | "overlay" | "probe";
type Highlight = "none" | "selected" | "nearest" | "at" | "probe" | "within";

interface TileCell {
  readonly key: string;
  readonly label: string;
  readonly bounds: Bounds2D;
}

interface QueryState {
  readonly point: Point2D;
  readonly featuresAt: LayerFeature[];
  readonly nearest: LayerNearest[];
  within: LayerNearest[];
  radius: number;
  readonly elevation: number | undefined;
  readonly slope: SlopeAspect | undefined;
  readonly demElevation: number | undefined;
}

interface OverlayState {
  readonly layerA: string;
  readonly layerB: string;
  readonly result: OverlayResult;
}

interface Selected {
  readonly layer: string;
  readonly id: string;
}

interface ProbeHistoryEntry {
  readonly tile: TileCell;
  readonly features: LayerFeature[];
}

interface ProbeState {
  index: number;
  readonly total: number;
  current: TileCell | null;
  readonly history: ProbeHistoryEntry[];
}

interface ContourBundle {
  readonly tin: ContourLine[];
  readonly dem: ReadonlyArray<{ level: number; lines: ContourLine[] }>;
}

interface LabelSpec {
  readonly x: number;
  readonly y: number;
  readonly text: string;
  readonly fill: string;
  readonly size: number;
  readonly anchor: "start" | "middle" | "end";
}

const HIGHLIGHT_STYLES: Readonly<
  Record<Exclude<Highlight, "none">, { readonly stroke: string; readonly width: number }>
> = {
  selected: { stroke: theme.text, width: 2.8 },
  nearest: { stroke: theme.hot, width: 2.5 },
  at: { stroke: theme.good, width: 2.2 },
  within: { stroke: theme.accent, width: 2 },
  probe: { stroke: "#e879f9", width: 2.2 },
};

/* -------------------------------------------------------------------------- */
/* Formatting helpers                                                          */
/* -------------------------------------------------------------------------- */

function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "—";
  const factor = 10 ** digits;
  return String(Math.round(value * factor) / factor);
}

function coordPx(value: number): string {
  return String(Math.round(value * 100) / 100);
}

function boundsText(bounds: Bounds2D): string {
  return `[${fmt(bounds.min[0])}, ${fmt(bounds.min[1])}] – [${fmt(bounds.max[0])}, ${fmt(bounds.max[1])}]`;
}

function propertiesText(properties: Record<string, unknown>): string {
  let text: string;
  try {
    text = JSON.stringify(properties);
  } catch {
    text = String(properties);
  }
  if (text === undefined) text = "{}";
  return text.length > 170 ? `${text.slice(0, 167)}…` : text;
}

function featureKey(layer: string, id: string): string {
  return `${layer}\u0001${id}`;
}

interface GeometryParts {
  readonly polygons: readonly (readonly (readonly Point2D[])[])[];
  readonly lines: readonly (readonly Point2D[])[];
  readonly points: readonly Point2D[];
}

function splitGeometry(geometry: FeatureGeometry): GeometryParts {
  switch (geometry.type) {
    case "Point":
      return { polygons: [], lines: [], points: [geometry.coordinates] };
    case "MultiPoint":
      return { polygons: [], lines: [], points: geometry.coordinates };
    case "LineString":
      return { polygons: [], lines: [geometry.coordinates], points: [] };
    case "MultiLineString":
      return { polygons: [], lines: geometry.coordinates, points: [] };
    case "Polygon":
      return { polygons: [geometry.coordinates], lines: [], points: [] };
    case "MultiPolygon":
      return { polygons: geometry.coordinates, lines: [], points: [] };
    default:
      return { polygons: [], lines: [], points: [] };
  }
}

/* -------------------------------------------------------------------------- */
/* App definition                                                              */
/* -------------------------------------------------------------------------- */

export const gisApp: AppDefinition = {
  id: "gis",
  code: "A7",
  name: "GIS",
  tagline: "Index places, query space and probe terrain on a map.",
  summary:
    "Load a small 2-D map of points, polygons and lines, click to run exact contains-point, nearest and radius queries, overlay two polygon layers, and switch between real geohash and Hilbert tile keys. Terrain presets add a TIN and raster DEM with elevation, slope, aspect, heat cells and contours. Every answer, count and key shown comes from GisSolver / Terrain / RasterDem.",
  useCases:
    "A mapping product answers questions such as which places lie inside a region, which feature is nearest to a click, which features sit within a delivery radius, and how two sets of polygon boundaries overlap. Spatial indexes make those questions fast on large maps, but the exactness of a query, the meaning of a polygon overlay and the rounding of a tile key are easy to get subtly wrong. This workbench lets you edit a modest map, click and query the live solver, overlay two polygon layers with attribute joins, and probe elevation, slope and contours on a TIN and raster DEM. Switching the tile overlay between geohash and Hilbert shows how the same plane is bucketed into real index keys, while the step transport walks those tiles one at a time.",
  solver: "GisSolver",
  mount(host: HTMLElement): AppInstance {
    let stage: StageHandle;
    let ticker: Ticker | null = null;

    const state = {
      preset: PRESETS[0],
      solver: null as GisSolver | null,
      radius: PRESETS[0].radius,
      tileMode: "none" as TileMode,
      tiles: [] as TileCell[],
      query: null as QueryState | null,
      overlay: null as OverlayState | null,
      selected: null as Selected | null,
      probe: null as ProbeState | null,
      inspectorMode: "query" as InspectorMode,
      contours: null as ContourBundle | null,
      hover: null as Point2D | null,
      hoverKey: null as string | null,
    };

    const noteEl = htmlEl("p", { className: "wb-hint" });
    const messageEl = htmlEl("p", {
      className: "wb-msg",
      attrs: { role: "status", "aria-live": "polite" },
    });
    messageEl.hidden = true;

    let addLayerSelect: HTMLSelectElement | null = null;
    let addGeometrySelect: HTMLSelectElement | null = null;
    let addXInput: HTMLInputElement | null = null;
    let addYInput: HTMLInputElement | null = null;
    let addWInput: HTMLInputElement | null = null;
    let addHInput: HTMLInputElement | null = null;
    let addNameInput: HTMLInputElement | null = null;
    let overlayASelect: HTMLSelectElement | null = null;
    let overlayBSelect: HTMLSelectElement | null = null;

    /* ---------------------------------------------------------------------- */
    /* Workbench shell                                                        */
    /* ---------------------------------------------------------------------- */

    const wb = createWorkbench(host, {
      code: "A7",
      name: "GIS",
      tagline: "Index places, query space and probe terrain on a map.",
      summary:
        "A plain 2-D map where clicks run real featureAt / nearest / within / terrain queries, polygon overlays join attributes, and a probe walks real geohash or Hilbert tiles.",
      useCases:
        gisApp.useCases,
      solver: "GisSolver",
      stageTitle: "Map plane",
      stageNote:
        "Plain 2-D plane: x 0–100, y 0–80 with y up. Projections and lat/lon are out of scope in this library, so the geohash overlay encodes these plane coordinates as longitude/latitude (precision 2) and Hilbert uses bits 3 over the map bounds; both are real key functions, not a globe. The tile grid, query crosshair, radius circle, and feature shapes are hand-projected drawings around solver answers. R-tree/STR index nodes are private, so features are drawn from layer.toArray() and no index tree is drawn. Every query result, count, tile key, overlay face, elevation, slope and contour comes from GisSolver / Terrain / RasterDem calls.",
      statsTitle: "Solver state",
      inspectorTitle: "Inspector",
      logTitle: "Operation log",
      logCap: 180,
      transport: {
        label: "Tile probe",
        onPlay: () => playProbe(),
        onPause: () => pauseProbe(),
        onStep: () => stepProbe(),
        onReset: () => handleProbeReset(),
        onSpeed: (speed) => {
          ticker?.setInterval(Math.max(60, Math.round(PROBE_TICK_MS / speed)));
        },
      },
    });

    ticker = createTicker(onTick, PROBE_TICK_MS);
    wb.addCleanup(() => {
      ticker?.dispose();
      ticker = null;
    });

    const showMessage = (text: string, tone: Tone = "muted"): void => {
      messageEl.textContent = text;
      messageEl.className = `wb-msg wb-tone-${tone}`;
      messageEl.hidden = text.length === 0;
    };

    const fail = (text: string): void => {
      showMessage(text, "bad");
      wb.log.append(text, "bad");
    };

    /* ---------------------------------------------------------------------- */
    /* Stage                                                                  */
    /* ---------------------------------------------------------------------- */

    stage = createStage(wb.stageHost, {
      width: STAGE_W,
      height: STAGE_H,
      padding: STAGE_PADDING,
      world: { x: WORLD.min[0], y: WORLD.min[1], width: WORLD_W, height: WORLD_H },
      minWidth: 640,
      ariaLabel:
        "GIS map plane with feature layers, DEM heat cells, contours, tile overlay, query point and radius circle",
    });
    wb.addCleanup(() => stage.dispose());

    /**
     * The stage maps its world with y increasing downward. The GIS plane is y-up, so every
     * drawing/query coordinate passes through these two small wrappers; the stage's own mapping
     * still does the scaling and preserves clicks through the inverse transform.
     */
    function toPx(x: number, y: number): { x: number; y: number } {
      return stage.toPx(x, WORLD_H - y);
    }

    function fromPx(px: number, py: number): { x: number; y: number } {
      const mapped = stage.fromPx(px, py);
      return { x: mapped.x, y: WORLD_H - mapped.y };
    }

    const clipped = new Set<string>();
    const clippedLayers = new Set([
      "tiles",
      "heat",
      "contours",
      "shapes",
      "overlay",
      "markers",
    ]);

    function layer(name: string): SVGGElement {
      const group = stage.layer(name);
      if (clippedLayers.has(name) && !clipped.has(name)) {
        group.setAttribute("clip-path", `url(#${CLIP_ID})`);
        clipped.add(name);
      }
      if (name !== "shapes") group.setAttribute("pointer-events", "none");
      return group;
    }

    // World clip rectangle and grid/border are static scaffolding drawn around solver data.
    {
      const defs = svgEl("defs");
      const clip = svgEl("clipPath", { id: CLIP_ID });
      const topLeft = toPx(WORLD.min[0], WORLD.max[1]);
      const bottomRight = toPx(WORLD.max[0], WORLD.min[1]);
      clip.append(
        svgEl("rect", {
          x: topLeft.x,
          y: topLeft.y,
          width: bottomRight.x - topLeft.x,
          height: bottomRight.y - topLeft.y,
        }),
      );
      defs.append(clip);
      stage.svg.append(defs);
    }

    /* ---------------------------------------------------------------------- */
    /* Scene helpers                                                          */
    /* ---------------------------------------------------------------------- */

    function worldBox(): { x: number; y: number; width: number; height: number } {
      const topLeft = toPx(WORLD.min[0], WORLD.max[1]);
      const bottomRight = toPx(WORLD.max[0], WORLD.min[1]);
      return {
        x: topLeft.x,
        y: topLeft.y,
        width: bottomRight.x - topLeft.x,
        height: bottomRight.y - topLeft.y,
      };
    }

    function eventToWorld(event: MouseEvent): { x: number; y: number } | null {
      const ctm = stage.svg.getScreenCTM();
      if (!ctm) return null;
      const point = stage.svg.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const mapped = point.matrixTransform(ctm.inverse());
      return fromPx(mapped.x, mapped.y);
    }

    function clampPoint(point: Point2D): Point2D {
      return [
        clamp(point[0], WORLD.min[0], WORLD.max[0]),
        clamp(point[1], WORLD.min[1], WORLD.max[1]),
      ];
    }

    function buildTiles(mode: TileMode): TileCell[] {
      const solver = state.solver;
      if (!solver || mode === "none") return [];
      if (mode === "geohash") {
        const totalBits = GEOHASH_PRECISION * 5;
        const lonBits = Math.ceil(totalBits / 2);
        const latBits = Math.floor(totalBits / 2);
        const cellLon = 360 / 2 ** lonBits;
        const cellLat = 180 / 2 ** latBits;
        const firstLon = Math.floor((WORLD.min[0] + 180) / cellLon);
        const lastLon = Math.floor((WORLD.max[0] + 180 - 1e-9) / cellLon);
        const firstLat = Math.floor((WORLD.min[1] + 90) / cellLat);
        const lastLat = Math.floor((WORLD.max[1] + 90 - 1e-9) / cellLat);
        const cells: TileCell[] = [];
        const seen = new Set<string>();
        for (let j = firstLat; j <= lastLat; j += 1) {
          for (let i = firstLon; i <= lastLon; i += 1) {
            const lon = -180 + (i + 0.5) * cellLon;
            const lat = -90 + (j + 0.5) * cellLat;
            const key = solver.geohash([lon, lat], GEOHASH_PRECISION);
            if (seen.has(key)) continue;
            seen.add(key);
            cells.push({ key, label: key, bounds: geohashDecode(key).bounds });
          }
        }
        return cells;
      }
      const count = 2 ** HILBERT_BITS;
      const width = WORLD_W / count;
      const height = WORLD_H / count;
      const cells: TileCell[] = [];
      for (let j = 0; j < count; j += 1) {
        for (let i = 0; i < count; i += 1) {
          const center: Point2D = [
            WORLD.min[0] + (i + 0.5) * width,
            WORLD.min[1] + (j + 0.5) * height,
          ];
          const key = solver.hilbertKey(center, { bounds: WORLD, bits: HILBERT_BITS });
          cells.push({
            key: key.toString(),
            label: key.toString(),
            bounds: hilbertCellBounds(key, WORLD, HILBERT_BITS),
          });
        }
      }
      return cells;
    }

    function tileAt(point: Point2D): TileCell | null {
      const solver = state.solver;
      if (!solver || state.tileMode === "none") return null;
      if (state.tileMode === "geohash") {
        const key = solver.geohash(point, GEOHASH_PRECISION);
        return { key, label: key, bounds: geohashDecode(key).bounds };
      }
      const key = solver.hilbertKey(point, { bounds: WORLD, bits: HILBERT_BITS });
      return {
        key: key.toString(),
        label: key.toString(),
        bounds: hilbertCellBounds(key, WORLD, HILBERT_BITS),
      };
    }

    function collectContours(): ContourBundle {
      const solver = state.solver;
      const ts = state.preset.terrain;
      if (!solver || !ts) return { tin: [], dem: [] };
      const tin = solver.contours(ts.contourInterval);
      const dem = ts.dem
        ? (ts.demContourLevels ?? []).map((level) => ({
            level,
            lines: solver.demContours(level),
          }))
        : [];
      return { tin, dem };
    }

    /* ---------------------------------------------------------------------- */
    /* Controls                                                               */
    /* ---------------------------------------------------------------------- */

    function buildControls(): void {
      wb.tools.replaceChildren();
      const preset = state.preset;
      const names = state.solver?.layerNames() ?? [];
      const nameOptions = names.map((name) => ({ label: name, value: name }));

      const viewBar = createToolbar({ ariaLabel: "Scenario, tiles and query radius" });
      viewBar.select(
        "Scenario",
        PRESETS.map((entry) => ({ label: entry.label, value: entry.id })),
        preset.id,
        (value) => loadPreset(value),
      );
      viewBar.select(
        "Tile overlay",
        [
          { label: "Off", value: "none" },
          { label: `Geohash · precision ${GEOHASH_PRECISION}`, value: "geohash" },
          { label: `Hilbert · bits ${HILBERT_BITS}`, value: "hilbert" },
        ],
        state.tileMode,
        (value) => setTileMode(value),
      );
      viewBar.range("Query radius", {
        min: 0,
        max: RADIUS_MAX,
        step: 1,
        value: state.radius,
        format: (value) => fmt(value, 0),
        onInput: (value) => setRadius(value),
      });
      wb.tools.append(viewBar.element);

      const queryBar = createToolbar({ ariaLabel: "Queries" });
      queryBar.button("Query preset point", () => runQuery(preset.initialQuery), {
        primary: true,
        title: "featuresAt, nearest, within, elevationAt, slopeAt and demElevationAt at the scenario's initial point",
      });
      queryBar.button("Clear query", () => clearQuery(), {
        title: "Clear query highlights, the radius circle and the selection",
      });
      wb.tools.append(queryBar.element);

      const overlayBar = createToolbar({ ariaLabel: "Polygon overlay" });
      overlayASelect = overlayBar.select(
        "Overlay A",
        nameOptions,
        preset.overlay?.layerA ?? names[0] ?? "",
        () => {},
      );
      overlayBSelect = overlayBar.select(
        "Overlay B",
        nameOptions,
        preset.overlay?.layerB ?? names[1] ?? names[0] ?? "",
        () => {},
      );
      overlayBar.button("Run overlay", () => runOverlay(), {
        primary: true,
        title: "overlay(layerA, layerB): polygon arrangement with attribute join",
      });
      overlayBar.button("Clear overlay", () => clearOverlay(), {
        title: "Remove the overlay drawing and table",
      });
      wb.tools.append(overlayBar.element);

      const editBar = createToolbar({ ariaLabel: "Feature editor" });
      addLayerSelect = editBar.select("New feature layer", nameOptions, names[0] ?? "", () => {});
      addGeometrySelect = editBar.select(
        "Geometry",
        [
          { label: "Point", value: "Point" },
          { label: "Polygon (rectangle)", value: "Polygon" },
        ],
        "Point",
        () => {},
      );
      addXInput = editBar.text("X or x0", {
        value: "50",
        width: "68px",
        inputMode: "decimal",
        onInput: () => {},
        onEnter: () => addFeature(),
      });
      addYInput = editBar.text("Y or y0", {
        value: "40",
        width: "68px",
        inputMode: "decimal",
        onInput: () => {},
        onEnter: () => addFeature(),
      });
      addWInput = editBar.text("Width", {
        value: "20",
        width: "68px",
        inputMode: "decimal",
        onInput: () => {},
        onEnter: () => addFeature(),
      });
      addHInput = editBar.text("Height", {
        value: "16",
        width: "68px",
        inputMode: "decimal",
        onInput: () => {},
        onEnter: () => addFeature(),
      });
      addNameInput = editBar.text("Name", {
        value: "New place",
        width: "120px",
        onInput: () => {},
        onEnter: () => addFeature(),
      });
      editBar.button("Add feature", () => addFeature(), {
        primary: true,
        title: "addFeature({geometry, properties}, layer) with validated coordinates",
      });
      editBar.button("Delete selected", () => deleteSelected(), {
        tone: "hot",
        title: "delete(selected.id, selected.layer)",
      });
      editBar.button("Clear selection", () => clearSelection(), {
        title: "Drop the selected-feature highlight",
      });
      wb.tools.append(editBar.element);

      noteEl.textContent = preset.description;
      wb.tools.append(noteEl, messageEl);
    }

    function updateLegend(): void {
      const preset = state.preset;
      const items: LegendItem[] = preset.layers.map((entry, index) => {
        const style = styleForLayer(entry.name, index);
        return { label: entry.name, color: style.color, shape: "square" as const };
      });
      items.push(
        { label: "Selected feature", color: theme.text, shape: "square" },
        { label: "Nearest feature", color: theme.hot, shape: "dot" },
        { label: "featuresAt / containsPoint", color: theme.good, shape: "dot" },
        { label: "within radius", color: theme.accent, shape: "dot" },
        { label: "Tile probe tile / features", color: "#e879f9", shape: "line" },
      );
      if (preset.terrain?.dem) {
        items.push({ label: "DEM heat (low → high)", color: heatColor(0.82), shape: "square" });
      }
      if (preset.terrain) items.push({ label: "TIN contours", color: "#ffd166", shape: "line" });
      if (preset.terrain?.dem) {
        items.push({ label: "DEM contours", color: theme.bad, shape: "dashed" });
      }
      legend(wb.legendHost, items);
    }

    /* ---------------------------------------------------------------------- */
    /* Scenario load                                                          */
    /* ---------------------------------------------------------------------- */

    function loadPreset(id: string): void {
      const preset = PRESETS.find((entry) => entry.id === id) ?? PRESETS[0];
      ticker?.stop();
      wb.transport?.setPlaying(false);
      state.preset = preset;
      state.radius = preset.radius;
      state.tileMode = "none";
      state.tiles = [];
      state.query = null;
      state.overlay = null;
      state.selected = null;
      state.probe = null;
      state.inspectorMode = "query";
      state.contours = null;
      state.hover = null;
      state.hoverKey = null;

      const solver = new GisSolver({
        layers: preset.layers.map((entry) => entry.name),
        tileBounds: WORLD,
        hilbertBits: HILBERT_BITS,
      });
      state.solver = solver;

      let loaded = 0;
      for (const layerSpec of preset.layers) {
        for (const feature of layerSpec.features) {
          try {
            // Real solver inserts; ids are supplied by the scenario for stable highlight keys.
            solver.addFeature(
              { id: feature.id, geometry: feature.geometry, properties: feature.properties },
              layerSpec.name,
            );
            loaded += 1;
          } catch (error) {
            wb.log.append(
              `scenario ${preset.label}: insert ${layerSpec.name}/${feature.id} failed — ${errorMessage(error)}`,
              "bad",
            );
          }
        }
      }

      if (preset.terrain) {
        try {
          solver.buildTerrain(preset.terrain.samples);
          if (preset.terrain.dem) solver.buildDem(preset.terrain.dem);
        } catch (error) {
          wb.log.append(`scenario ${preset.label}: terrain/DEM build failed — ${errorMessage(error)}`, "bad");
        }
      }

      updateLegend();
      buildControls();
      wb.log.append(
        `scenario "${preset.label}" → ${loaded} feature(s) in ${preset.layers.length} layer(s)${
          preset.terrain ? " · TIN + raster DEM" : ""
        }`,
        "accent",
      );
      runQuery(preset.initialQuery);
    }

    /* ---------------------------------------------------------------------- */
    /* Query runners                                                          */
    /* ---------------------------------------------------------------------- */

    function clearProbeSilently(): void {
      if (state.probe === null) return;
      ticker?.stop();
      wb.transport?.setPlaying(false);
      state.probe = null;
      if (state.inspectorMode === "probe") {
        state.inspectorMode = state.overlay ? "overlay" : "query";
      }
    }

    function runQuery(point: Point2D, options: { select?: boolean } = {}): void {
      const solver = state.solver;
      if (!solver) return;
      const safe = clampPoint(point);
      if (!Number.isFinite(safe[0]) || !Number.isFinite(safe[1])) {
        fail("Query point must be a finite (x, y) pair.");
        return;
      }
      clearProbeSilently();
      try {
        const featuresAt = solver.featuresAt(safe);
        const nearest = solver.nearest(safe, 3);
        const within = solver.within(safe, state.radius);
        const elevation = solver.elevationAt(safe);
        const slope = solver.slopeAt(safe);
        const demElevation = solver.demElevationAt(safe);
        state.query = {
          point: safe,
          featuresAt,
          nearest,
          within,
          radius: state.radius,
          elevation,
          slope,
          demElevation,
        };
        state.inspectorMode = "query";
        if (options.select !== false) {
          const at = featuresAt[0];
          const near = nearest[0];
          state.selected = at
            ? { layer: at.layer, id: at.feature.id }
            : near
              ? { layer: near.layer, id: near.feature.id }
              : null;
        }
        const nearText = nearest[0]
          ? `${nearest[0].layer} · ${nearest[0].feature.id} @ ${fmt(nearest[0].distance)}`
          : "none";
        const queryText = `query (${fmt(safe[0])}, ${fmt(safe[1])}) → ${featuresAt.length} at point · nearest ${nearText} · ${within.length} within r=${fmt(state.radius)}`;
        wb.log.append(queryText, "accent");
        if (elevation !== undefined || slope !== undefined || demElevation !== undefined) {
          wb.log.append(
            `terrain probe → elevationAt ${elevation !== undefined ? fmt(elevation) : "—"} · slopeAt ${
              slope ? `${fmt((slope.slope * 180) / Math.PI)}°` : "—"
            } · demElevationAt ${demElevation !== undefined ? fmt(demElevation) : "—"}`,
            "muted",
          );
        }
        showMessage(queryText, "accent");
      } catch (error) {
        fail(`query failed — ${errorMessage(error)}`);
        return;
      }
      render();
    }

    function setRadius(value: number): void {
      if (!Number.isFinite(value)) return;
      const radius = clamp(value, 0, RADIUS_MAX);
      state.radius = radius;
      const solver = state.solver;
      const current = state.query;
      if (current && solver) {
        try {
          current.radius = radius;
          current.within = solver.within(current.point, radius);
        } catch (error) {
          fail(`within failed — ${errorMessage(error)}`);
          return;
        }
        wb.log.append(
          `within((${fmt(current.point[0])}, ${fmt(current.point[1])}), ${fmt(radius)}) → ${current.within.length} feature(s)`,
          "accent",
        );
        showMessage(
          `radius ${fmt(radius)} → ${current.within.length} feature(s) within ${fmt(radius)} of the query point.`,
          "accent",
        );
      } else {
        wb.log.append(`query radius → ${fmt(radius)} (no query yet)`, "muted");
      }
      render();
    }

    function clearQuery(): void {
      clearProbeSilently();
      state.query = null;
      state.selected = null;
      state.inspectorMode = state.overlay ? "overlay" : "query";
      showMessage("query cleared — click the map to query again.", "muted");
      wb.log.append("query cleared", "muted");
      render();
    }

    function clearOverlay(): void {
      if (state.overlay === null) {
        showMessage("No overlay is drawn yet.", "muted");
        return;
      }
      const { layerA, layerB } = state.overlay;
      state.overlay = null;
      if (state.inspectorMode === "overlay") {
        state.inspectorMode = state.probe ? "probe" : "query";
      }
      wb.log.append(`overlay cleared (${layerA} × ${layerB})`, "muted");
      showMessage("overlay cleared.", "muted");
      render();
    }

    function setTileMode(value: string): void {
      const mode: TileMode = value === "geohash" || value === "hilbert" ? value : "none";
      if (mode === state.tileMode) return;
      clearProbeSilently();
      state.tileMode = mode;
      state.hover = null;
      state.hoverKey = null;
      state.tiles = buildTiles(mode);
      wb.transport?.setPlaying(false);
      const detail =
        mode === "none"
          ? "tile overlay off"
          : `tile overlay ${mode} → ${state.tiles.length} real key(s) ${
              mode === "geohash"
                ? `via geohash(point, precision=${GEOHASH_PRECISION})`
                : `via hilbertKey(point, {bounds, bits=${HILBERT_BITS}})`
            }`;
      wb.log.append(detail, "accent");
      showMessage(
        mode === "none"
          ? "Tile overlay off."
          : `${mode} tiles: ${state.tiles.length} cells. Keys from ${
              mode === "geohash"
                ? `solver.geohash(point, ${GEOHASH_PRECISION})`
                : `solver.hilbertKey(point, {bounds: WORLD, bits: ${HILBERT_BITS}})`
            }; hover to highlight, Step/Play to probe.`,
        "accent",
      );
      render();
    }

    /* ---------------------------------------------------------------------- */
    /* Overlay                                                                */
    /* ---------------------------------------------------------------------- */

    function runOverlay(): void {
      const solver = state.solver;
      if (!solver) return;
      const layerA = overlayASelect?.value ?? "";
      const layerB = overlayBSelect?.value ?? "";
      if (!solver.hasLayer(layerA) || !solver.hasLayer(layerB)) {
        fail("Overlay needs two existing layers — choose Overlay A and Overlay B.");
        return;
      }
      if (layerA === layerB) {
        fail("Overlay needs two different polygon layers.");
        return;
      }
      const problems: string[] = [];
      for (const name of [layerA, layerB]) {
        const layer = solver.layer(name);
        if (!layer || layer.size === 0) {
          problems.push(`${name} has no features`);
          continue;
        }
        const nonPolygon = layer
          .toArray()
          .find((feature) => feature.geometry.type !== "Polygon" && feature.geometry.type !== "MultiPolygon");
        if (nonPolygon) {
          problems.push(`${name} contains non-polygon feature ${nonPolygon.id} (${nonPolygon.geometry.type})`);
        }
      }
      if (problems.length > 0) {
        fail(`Overlay needs two polygon-only, non-empty layers — ${problems.join("; ")}.`);
        return;
      }
      try {
        // Real solver overlay: arrangement graph + attribute join of both polygon layers.
        const result = solver.overlay(layerA, layerB);
        clearProbeSilently();
        state.overlay = { layerA, layerB, result };
        state.inspectorMode = "overlay";
        const both = result.faces.filter(
          (face) => face.featuresA.length > 0 && face.featuresB.length > 0,
        ).length;
        const message = `overlay("${layerA}", "${layerB}") → ${result.faces.length} face(s) · ${both} with both attributes · Euler χ ${result.eulerCharacteristic}`;
        wb.log.append(message, "accent");
        showMessage(message, "accent");
        render();
      } catch (error) {
        fail(`overlay failed — ${errorMessage(error)}`);
      }
    }

    /* ---------------------------------------------------------------------- */
    /* Feature editing                                                        */
    /* ---------------------------------------------------------------------- */

    function readNumber(input: HTMLInputElement | null): number | null {
      if (!input) return null;
      const raw = input.value.trim();
      if (raw.length === 0) return null;
      const value = Number(raw);
      return Number.isFinite(value) ? value : null;
    }

    function invalidateAfterEdit(): void {
      if (state.overlay) {
        wb.log.append(
          `overlay cleared — layer contents changed (${state.overlay.layerA} × ${state.overlay.layerB})`,
          "muted",
        );
        state.overlay = null;
        if (state.inspectorMode === "overlay") state.inspectorMode = "query";
      }
      if (state.probe) {
        ticker?.stop();
        wb.transport?.setPlaying(false);
        state.probe = null;
        if (state.inspectorMode === "probe") state.inspectorMode = "query";
        wb.log.append("tile probe reset — layer contents changed", "muted");
      }
    }

    function addFeature(): void {
      const solver = state.solver;
      if (!solver) return;
      const layerName = addLayerSelect?.value ?? "";
      if (!solver.hasLayer(layerName)) {
        fail("Add feature: choose an existing layer.");
        return;
      }
      const x = readNumber(addXInput);
      const y = readNumber(addYInput);
      if (x === null || y === null) {
        fail("Add feature: X and Y must be finite numbers.");
        return;
      }
      if (x < WORLD.min[0] || x > WORLD.max[0] || y < WORLD.min[1] || y > WORLD.max[1]) {
        fail(
          `Add feature: (${fmt(x)}, ${fmt(y)}) is outside the map [${WORLD.min[0]}–${WORLD.max[0]}] × [${WORLD.min[1]}–${WORLD.max[1]}].`,
        );
        return;
      }
      const geometryKind = addGeometrySelect?.value ?? "Point";
      let geometry: FeatureGeometry;
      if (geometryKind === "Polygon") {
        const width = readNumber(addWInput);
        const height = readNumber(addHInput);
        if (width === null || height === null || !(width > 0) || !(height > 0)) {
          fail("Add feature: polygon width and height must be positive finite numbers.");
          return;
        }
        if (x + width > WORLD.max[0] || y + height > WORLD.max[1]) {
          fail(
            `Add feature: rectangle x0+w=${fmt(x + width)}, y0+h=${fmt(y + height)} exceeds the map bound (${WORLD.max[0]}, ${WORLD.max[1]}).`,
          );
          return;
        }
        geometry = {
          type: "Polygon",
          coordinates: [
            [
              [x, y],
              [x + width, y],
              [x + width, y + height],
              [x, y + height],
              [x, y],
            ],
          ],
        };
      } else {
        geometry = { type: "Point", coordinates: [x, y] };
      }
      const name = (addNameInput?.value ?? "").trim().slice(0, 60);
      const properties: Record<string, unknown> = { added: true };
      if (name.length > 0) properties.name = name;
      try {
        // Real solver insert; generated id is returned by the layer.
        const added = solver.addFeature({ geometry, properties }, layerName);
        state.selected = { layer: layerName, id: added.id };
        invalidateAfterEdit();
        wb.log.append(
          `addFeature("${layerName}") → ${added.id} (${geometry.type}, bounds ${boundsText(geometryBounds(added.geometry))})`,
          "good",
        );
        if (state.query) {
          runQuery(state.query.point, { select: false });
        } else {
          render();
        }
        showMessage(`addFeature → ${layerName} · ${added.id} (${geometry.type})`, "good");
      } catch (error) {
        fail(`addFeature failed — ${errorMessage(error)}`);
      }
    }

    function deleteSelected(): void {
      const solver = state.solver;
      if (!solver) return;
      const selected = state.selected;
      if (!selected) {
        fail("Delete selected: select a feature first (click the map or a query table row).");
        return;
      }
      const feature = solver.get(selected.id, selected.layer);
      if (!feature) {
        state.selected = null;
        fail(`Delete selected: ${selected.layer} · ${selected.id} is no longer present.`);
        render();
        return;
      }
      try {
        const removed = solver.delete(selected.id, selected.layer);
        if (!removed) {
          fail(`Delete selected: ${selected.layer} · ${selected.id} was not deleted.`);
          return;
        }
        const bounds = boundsText(geometryBounds(feature.geometry));
        state.selected = null;
        invalidateAfterEdit();
        wb.log.append(
          `delete("${selected.id}", "${selected.layer}") → removed (${feature.geometry.type}, bounds ${bounds})`,
          "hot",
        );
        if (state.query) {
          runQuery(state.query.point, { select: false });
        } else {
          render();
        }
        showMessage(`deleted ${selected.layer} · ${selected.id}`, "hot");
      } catch (error) {
        fail(`delete failed — ${errorMessage(error)}`);
      }
    }

    function clearSelection(): void {
      if (state.selected === null) {
        showMessage("No feature is selected.", "muted");
        return;
      }
      state.selected = null;
      wb.log.append("selection cleared", "muted");
      showMessage("selection cleared.", "muted");
      render();
    }

    function selectFeature(layer: string, id: string, source: string): void {
      const solver = state.solver;
      if (!solver) return;
      const feature = solver.get(id, layer);
      if (!feature) {
        fail(`Feature ${layer} · ${id} is no longer present.`);
        return;
      }
      state.selected = { layer, id };
      wb.log.append(
        `selected ${layer} · ${id} (${feature.geometry.type}) via ${source} · bounds ${boundsText(geometryBounds(feature.geometry))}`,
        "hot",
      );
      render();
    }

    /* ---------------------------------------------------------------------- */
    /* Tile probe (transport)                                                 */
    /* ---------------------------------------------------------------------- */

    function handleProbeReset(): void {
      const had = state.probe !== null;
      clearProbeSilently();
      wb.log.append(had ? "tile probe reset" : "tile probe reset (nothing was running)", "muted");
      showMessage(
        state.tileMode === "none"
          ? "Tile probe reset. Choose Geohash or Hilbert in the Tile overlay control first."
          : "Tile probe reset. Press Step or Play to walk the real tiles again.",
        "muted",
      );
      render();
    }

    function ensureProbe(): boolean {
      if (!state.solver) return false;
      if (state.tileMode === "none") {
        fail("Tile probe needs a tile overlay — choose Geohash or Hilbert in the Tile overlay control.");
        return false;
      }
      if (state.tiles.length === 0) state.tiles = buildTiles(state.tileMode);
      if (state.tiles.length === 0) {
        fail("Tile probe: no tiles were produced for this overlay.");
        return false;
      }
      if (state.probe === null) {
        state.probe = { index: -1, total: state.tiles.length, current: null, history: [] };
      }
      return true;
    }

    function stepProbe(): void {
      const solver = state.solver;
      if (!solver) return;
      if (!ensureProbe()) {
        wb.transport?.setPlaying(false);
        ticker?.stop();
        render();
        return;
      }
      const probe = state.probe;
      if (probe === null) return;
      if (probe.index >= probe.total - 1) {
        ticker?.stop();
        wb.transport?.setPlaying(false);
        wb.log.append(
          `tile probe already at ${probe.total}/${probe.total} — press Reset to walk again`,
          "muted",
        );
        render();
        return;
      }
      probe.index += 1;
      const tile = state.tiles[probe.index];
      if (!tile) return;
      try {
        // Real solver window query against the real tile bounds.
        const features = solver.searchAll(tile.bounds, { exact: true });
        probe.current = tile;
        probe.history.push({ tile, features });
        state.inspectorMode = "probe";
        wb.log.append(
          `tile probe ${probe.index + 1}/${probe.total} · ${tile.key} · searchAll(bounds) → ${features.length} intersecting feature(s)`,
          "accent",
        );
        showMessage(
          `tile probe ${probe.index + 1}/${probe.total}: ${tile.key} → ${features.length} feature(s) intersecting its bounds.`,
          "accent",
        );
      } catch (error) {
        fail(`tile probe failed — ${errorMessage(error)}`);
        return;
      }
      render();
    }

    function playProbe(): void {
      if (!ensureProbe()) {
        wb.transport?.setPlaying(false);
        render();
        return;
      }
      const probe = state.probe;
      if (probe && probe.index >= probe.total - 1) {
        state.probe = { index: -1, total: state.tiles.length, current: null, history: [] };
        wb.log.append("tile probe restarted", "muted");
      }
      ticker?.start();
      wb.transport?.setStatus("Probing tiles — walking real geohash/Hilbert keys", "accent");
    }

    function pauseProbe(): void {
      ticker?.stop();
      wb.transport?.setStatus("Paused", "muted");
      wb.log.append("tile probe paused", "muted");
    }

    function onTick(): void {
      const probe = state.probe;
      if (probe === null) return;
      if (probe.index >= probe.total - 1) {
        ticker?.stop();
        wb.transport?.setPlaying(false);
        return;
      }
      stepProbe();
      const next = state.probe;
      if (next && next.index >= next.total - 1) {
        ticker?.stop();
        wb.transport?.setPlaying(false);
      }
    }

    /* ---------------------------------------------------------------------- */
    /* Rendering: panels                                                      */
    /* ---------------------------------------------------------------------- */

    function selectedFeature(): { layer: string; feature: Feature } | null {
      const solver = state.solver;
      const selected = state.selected;
      if (!solver || !selected) return null;
      const feature = solver.get(selected.id, selected.layer);
      return feature ? { layer: selected.layer, feature } : null;
    }

    function featureLabel(feature: Feature): string {
      const name = feature.properties.name;
      return typeof name === "string" && name.length > 0 ? name : feature.id;
    }

    function updatePanels(): void {
      const solver = state.solver;
      if (!solver) return;
      const preset = state.preset;
      const names = solver.layerNames();
      const counts = names
        .map((name) => `${name} ${solver.layer(name)?.size ?? 0}`)
        .join(" · ");
      const total = solver.toArray().length;
      const terrain = solver.terrain;
      const dem = solver.dem;
      const terrainParts: string[] = [];
      if (terrain) {
        terrainParts.push(`TIN ${terrain.sampleCount} samples / ${terrain.triangleCount} triangles`);
      }
      if (dem) terrainParts.push(`DEM ${dem.width}×${dem.height} / ${dem.patchCount} patches`);
      const contours = state.contours;
      const contourText = contours
        ? `TIN ${contours.tin.length} line(s)@${preset.terrain?.contourInterval ?? "—"} · DEM ${contours.dem
            .map((entry) => `${entry.level}:${entry.lines.length}`)
            .join(", ") || "—"}`
        : "—";

      let validation = "valid";
      let validationTone: Tone = "good";
      try {
        const result = solver.validate();
        validation = result === true ? "valid" : String(result);
        validationTone = result === true ? "good" : "bad";
      } catch (error) {
        validation = errorMessage(error);
        validationTone = "bad";
      }

      const q = state.query;
      const probe = state.probe;
      const overlay = state.overlay;
      const rows: InspectorKeyValue[] = [
        { key: "Scenario", value: preset.label, tone: "muted" },
        { key: "Layers", value: `${names.length} · ${counts}`, tone: "muted" },
        { key: "Features", value: `${total} total`, tone: "muted" },
        {
          key: "Terrain / DEM",
          value: terrainParts.length > 0 ? terrainParts.join(" · ") : "none in this scenario",
          tone: terrainParts.length > 0 ? "accent" : "muted",
        },
        {
          key: "Contours",
          value: terrainParts.length > 0 ? contourText : "—",
          tone: terrainParts.length > 0 ? "muted" : "muted",
        },
        {
          key: "Last query",
          value: q
            ? `at ${q.featuresAt.length} · nearest ${
                q.nearest[0] ? fmt(q.nearest[0].distance) : "—"
              } · within ${q.within.length} @ r=${fmt(q.radius)}`
            : "none — click the map",
          tone: q ? "accent" : "muted",
        },
        {
          key: "Within radius",
          value: `r = ${fmt(state.radius)} (Euclidean, all layers)`,
          tone: "muted",
        },
        {
          key: "Tiles",
          value:
            state.tileMode === "none"
              ? "off"
              : `${state.tileMode} · ${state.tiles.length} cells${
                  state.tileMode === "geohash"
                    ? ` · precision ${GEOHASH_PRECISION}`
                    : ` · bits ${HILBERT_BITS}`
                }`,
          tone: state.tileMode === "none" ? "muted" : "accent",
        },
        {
          key: "Tile under cursor",
          value:
            state.hover && state.hoverKey
              ? `${state.hoverKey} at (${fmt(state.hover[0])}, ${fmt(state.hover[1])})`
              : state.tileMode === "none"
                ? "off"
                : "move over the map",
          tone: state.hover ? "hot" : "muted",
        },
        {
          key: "Tile probe",
          value: probe
            ? probe.current
              ? `${probe.index + 1} / ${probe.total} · ${probe.current.key} · ${probe.history.length} walked`
              : `armed · 0 / ${probe.total}`
            : "idle",
          tone: probe ? "hot" : "muted",
        },
        {
          key: "Overlay",
          value: overlay
            ? `${overlay.layerA} × ${overlay.layerB} · ${overlay.result.faces.length} face(s) · χ ${overlay.result.eulerCharacteristic}`
            : "not run",
          tone: overlay ? "hot" : "muted",
        },
        { key: "solver.validate()", value: validation, tone: validationTone },
      ];
      wb.stats.setRows(rows);

      const selected = selectedFeature();
      const spar = q?.slope;
      const probeText = !terrain && !dem
        ? "no terrain/DEM in this scenario"
        : q === null
          ? "click the map"
          : [
              `elevationAt ${q.elevation !== undefined ? fmt(q.elevation) : "— (outside TIN)"}`,
              `slopeAt ${spar ? `${fmt((spar.slope * 180) / Math.PI)}°` : "—"}`,
              `aspect ${spar ? `${fmt((spar.aspect * 180) / Math.PI)}°` : "—"}`,
              `demElevationAt ${q.demElevation !== undefined ? fmt(q.demElevation) : "—"}`,
            ].join(" · ");
      const tileInfo = tileAt(q?.point ?? [0, 0]);
      const inspectorRows: InspectorKeyValue[] = [
        {
          key: "Selected",
          value: selected ? `${selected.layer} · ${selected.feature.id}` : "none — click a feature or table row",
          tone: selected ? "hot" : "muted",
        },
      ];
      if (selected) {
        inspectorRows.push(
          { key: "Name", value: featureLabel(selected.feature), tone: "muted" },
          { key: "Geometry", value: selected.feature.geometry.type, tone: "muted" },
          {
            key: "Bounds",
            value: boundsText(geometryBounds(selected.feature.geometry)),
            tone: "muted",
          },
          {
            key: "Properties",
            value: propertiesText(selected.feature.properties),
            tone: "muted",
          },
        );
      }
      inspectorRows.push(
        {
          key: "Query point",
          value: q ? `(${fmt(q.point[0])}, ${fmt(q.point[1])})` : "click the map",
          tone: q ? "accent" : "muted",
        },
        {
          key: "featuresAt",
          value: q ? `${q.featuresAt.length} feature(s)` : "—",
          tone: q && q.featuresAt.length > 0 ? "good" : "muted",
        },
        {
          key: "nearest",
          value:
            q && q.nearest[0]
              ? `${q.nearest[0].layer} · ${q.nearest[0].feature.id} @ ${fmt(q.nearest[0].distance)}`
              : "—",
          tone: q && q.nearest[0] ? "hot" : "muted",
        },
        {
          key: "within",
          value: q ? `${q.within.length} @ r=${fmt(q.radius)}` : `r=${fmt(state.radius)}`,
          tone: q && q.within.length > 0 ? "accent" : "muted",
        },
        {
          key: "Terrain probe",
          value: probeText,
          tone: q && (q.elevation !== undefined || q.slope !== undefined) ? "accent" : "muted",
        },
        {
          key: "Tile key",
          value:
            state.tileMode === "none"
              ? "off"
              : q
                ? `${state.tileMode} ${tileInfo?.key ?? "—"}`
                : `${state.tileMode} — click the map`,
          tone: state.tileMode === "none" ? "muted" : "accent",
        },
      );
      wb.inspector.setRows(inspectorRows);

      if (state.inspectorMode === "overlay" && overlay) {
        const result = overlay.result;
        const tableRows: InspectorTableRow[] = result.faces.map((face, index) => ({
          id: `ov|${face.faceId}`,
          cells: [
            String(index + 1),
            face.featuresA.length > 0 ? face.featuresA.join(", ") : "—",
            face.featuresB.length > 0 ? face.featuresB.join(", ") : "—",
            fmt(face.area),
            String(face.holes.length),
            propertiesText(face.attributes),
          ],
          tone: face.featuresA.length > 0 && face.featuresB.length > 0 ? "hot" : "muted",
        }));
        wb.inspector.setTable(
          ["#", `${overlay.layerA} features`, `${overlay.layerB} features`, "Area", "Holes", "Joined attributes"],
          tableRows,
          "The overlay returned no faces.",
        );
        wb.inspector.setAside(
          `overlay · ${overlay.layerA} × ${overlay.layerB} · ${result.faces.length} face(s) · χ ${result.eulerCharacteristic}`,
        );
      } else if (state.inspectorMode === "probe" && probe) {
        const tableRows: InspectorTableRow[] = [];
        for (const entry of probe.history) {
          const tileNumber = state.tiles.findIndex((tile) => tile.key === entry.tile.key) + 1;
          if (entry.features.length === 0) continue;
          for (const hit of entry.features) {
            tableRows.push({
              id: `q|probe|${hit.layer}|${hit.feature.id}`,
              cells: [
                `${tileNumber}`,
                entry.tile.key,
                hit.layer,
                hit.feature.id,
                hit.feature.geometry.type,
              ],
              tone: "accent",
            });
          }
        }
        wb.inspector.setTable(
          ["Tile", "Key", "Layer", "Feature", "Geometry"],
          tableRows,
          "No features intersect the tiles visited so far — press Step to walk further, or Reset.",
        );
        wb.inspector.setAside(
          `tile probe · ${probe.history.length}/${probe.total} walked${
            probe.current ? ` · current ${probe.current.key}` : ""
          }`,
        );
      } else {
        const tableRows: InspectorTableRow[] = [];
        if (q) {
          for (const hit of q.featuresAt) {
            tableRows.push({
              id: `q|at|${hit.layer}|${hit.feature.id}`,
              cells: ["at point", hit.layer, hit.feature.id, "0 (contains)", hit.feature.geometry.type],
              tone: "good",
            });
          }
          q.nearest.forEach((hit, index) => {
            tableRows.push({
              id: `q|near${index}|${hit.layer}|${hit.feature.id}`,
              cells: [
                `nearest #${index + 1}`,
                hit.layer,
                hit.feature.id,
                fmt(hit.distance),
                hit.feature.geometry.type,
              ],
              tone: index === 0 ? "hot" : "muted",
            });
          });
          for (const hit of q.within) {
            tableRows.push({
              id: `q|within|${hit.layer}|${hit.feature.id}`,
              cells: ["within", hit.layer, hit.feature.id, fmt(hit.distance), hit.feature.geometry.type],
              tone: "accent",
            });
          }
        }
        wb.inspector.setTable(
          ["Result", "Layer", "Feature", "Distance", "Geometry"],
          tableRows,
          q
            ? "The query returned no features at this point — click elsewhere on the map."
            : "Click the map to run featuresAt, nearest and within queries.",
        );
        wb.inspector.setAside(
          q
            ? `query (${fmt(q.point[0])}, ${fmt(q.point[1])}) · at ${q.featuresAt.length} · near ${q.nearest.length} · within ${q.within.length}`
            : "no query yet",
        );
      }

      const hoverInfo =
        state.hover && state.tileMode !== "none"
          ? ` · hover (${fmt(state.hover[0])}, ${fmt(state.hover[1])}) tile ${state.hoverKey ?? "—"}`
          : "";
      wb.setStageAside(
        `${preset.label} · ${total} feature(s) · ${
          state.tileMode === "none" ? "tiles off" : `${state.tileMode} ${state.tiles.length} tiles`
        }${q ? ` · query (${fmt(q.point[0])}, ${fmt(q.point[1])})` : ""}${hoverInfo}${
          overlay ? ` · overlay ${overlay.layerA}×${overlay.layerB}` : ""
        }${probe?.current ? ` · probe ${probe.current.key}` : ""}`,
      );

      const transport = wb.transport;
      if (transport) {
        transport.setLabel("Tile probe");
        if (probe) {
          transport.setStepCount(probe.index + 1, probe.total);
          if (probe.current) {
            const complete = probe.index + 1 >= probe.total;
            const currentHits = probe.history[probe.history.length - 1]?.features.length ?? 0;
            transport.setStatus(
              complete
                ? `Probe complete · ${probe.total} tiles walked · ${probe.history.reduce((sum, entry) => sum + entry.features.length, 0)} feature hit(s)`
                : `Tile ${probe.current.key} · ${currentHits} feature(s) in tile · ${probe.index + 1}/${probe.total}`,
              complete ? "good" : "accent",
            );
          } else {
            transport.setStatus(
              `Probe armed · ${probe.total} real ${state.tileMode} tiles — press Step or Play`,
              "accent",
            );
          }
        } else if (state.tileMode === "none") {
          transport.setStepCount(0, 0);
          transport.setStatus(
            "Idle — choose Geohash or Hilbert in Tile overlay, then Step/Play walks the tiles",
            "muted",
          );
        } else {
          transport.setStepCount(0, state.tiles.length);
          transport.setStatus(
            `Idle — Step/Play walks ${state.tiles.length} real ${state.tileMode} tiles`,
            "muted",
          );
        }
      }
    }

    /* ---------------------------------------------------------------------- */
    /* Rendering: stage                                                       */
    /* ---------------------------------------------------------------------- */

    function buildFocus(): {
      at: Set<string>;
      nearest: Set<string>;
      within: Set<string>;
      probe: Set<string>;
      selected: string | null;
      any: boolean;
    } {
      const at = new Set<string>();
      const nearest = new Set<string>();
      const within = new Set<string>();
      const probe = new Set<string>();
      const q = state.query;
      let any = false;
      if (q) {
        any = true;
        for (const hit of q.featuresAt) at.add(featureKey(hit.layer, hit.feature.id));
        const first = q.nearest[0];
        if (first) nearest.add(featureKey(first.layer, first.feature.id));
        for (const hit of q.within) within.add(featureKey(hit.layer, hit.feature.id));
      }
      const history = state.probe?.history ?? [];
      const current = history[history.length - 1];
      if (current) {
        any = true;
        for (const hit of current.features) probe.add(featureKey(hit.layer, hit.feature.id));
      }
      if (state.overlay) any = true;
      return {
        at,
        nearest,
        within,
        probe,
        selected: state.selected ? featureKey(state.selected.layer, state.selected.id) : null,
        any,
      };
    }

    function highlightFor(
      layer: string,
      id: string,
      focus: ReturnType<typeof buildFocus>,
    ): Highlight {
      const key = featureKey(layer, id);
      if (focus.selected === key) return "selected";
      if (focus.nearest.has(key)) return "nearest";
      if (focus.at.has(key)) return "at";
      if (focus.probe.has(key)) return "probe";
      if (focus.within.has(key)) return "within";
      return "none";
    }

    function polygonPath(rings: readonly (readonly Point2D[])[]): string {
      let d = "";
      for (const ring of rings) {
        if (ring.length === 0) continue;
        for (let index = 0; index < ring.length; index += 1) {
          const point = ring[index] as Point2D;
          const px = toPx(point[0], point[1]);
          d += `${index === 0 ? "M" : "L"}${coordPx(px.x)} ${coordPx(px.y)}`;
        }
        d += "Z";
      }
      return d;
    }

    function linePoints(coordinates: readonly Point2D[]): string {
      return coordinates
        .map((point) => {
          const px = toPx(point[0], point[1]);
          return `${coordPx(px.x)},${coordPx(px.y)}`;
        })
        .join(" ");
    }

    function drawFeature(
      group: SVGGElement,
      feature: Feature,
      style: LayerStyle,
      highlight: Highlight,
      dim: boolean,
      labels: LabelSpec[],
    ): void {
      const parts = splitGeometry(feature.geometry);
      const hi = highlight === "none" ? null : HIGHLIGHT_STYLES[highlight];
      const baseOpacity = dim ? 0.4 : 1;
      const stroke = hi?.stroke ?? style.color;
      const strokeWidth =
        hi?.width ?? (parts.points.length > 0 && parts.polygons.length === 0 && parts.lines.length === 0 ? 1.5 : 1.9);
      const dash = highlight === "none" && style.dash.length > 0 ? style.dash : undefined;

      for (const rings of parts.polygons) {
        const d = polygonPath(rings);
        if (d.length === 0) continue;
        const fillOpacity =
          highlight === "none" ? (dim ? 0.07 : 0.2) : highlight === "selected" ? 0.34 : 0.26;
        group.append(
          svgEl("path", {
            d,
            fill: style.color,
            "fill-opacity": fillOpacity,
            "fill-rule": "evenodd",
            stroke,
            "stroke-width": strokeWidth,
            "stroke-dasharray": dash,
            "stroke-opacity": 0.95,
            opacity: baseOpacity,
          }),
        );
      }

      for (const coordinates of parts.lines) {
        if (coordinates.length < 2) continue;
        group.append(
          svgEl("polyline", {
            points: linePoints(coordinates),
            fill: "none",
            stroke,
            "stroke-width": highlight === "none" ? 1.9 : strokeWidth + 1.1,
            "stroke-dasharray": dash,
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
            opacity: baseOpacity,
          }),
        );
      }

      for (const point of parts.points) {
        const px = toPx(point[0], point[1]);
        const radius =
          highlight === "selected" ? 7.2 : highlight !== "none" ? 6 : 4.1;
        group.append(
          svgEl("circle", {
            cx: px.x,
            cy: px.y,
            r: radius,
            fill: style.color,
            "fill-opacity": highlight === "none" ? 0.95 : 1,
            stroke: hi?.stroke ?? "#0b121a",
            "stroke-width": hi ? 2 : 1.3,
            opacity: baseOpacity,
          }),
        );
        if (hi) {
          group.append(
            svgEl("circle", {
              cx: px.x,
              cy: px.y,
              r: radius + 3.6,
              fill: "none",
              stroke: hi.stroke,
              "stroke-width": 1,
              opacity: 0.7,
              "pointer-events": "none",
            }),
          );
        }
      }

      const name = typeof feature.properties.name === "string" ? feature.properties.name : feature.id;
      const text =
        highlight === "selected"
          ? `${name} · ${feature.id}`
          : highlight === "none"
            ? parts.points.length > 0
              ? name
              : ""
            : name;
      if (text.length > 0) {
        if (parts.points.length > 0) {
          for (const point of parts.points) {
            const px = toPx(point[0], point[1]);
            labels.push({
              x: px.x + 8,
              y: px.y - 8,
              text,
              fill: hi?.stroke ?? theme.muted,
              size: highlight === "none" ? 9 : 10,
              anchor: "start",
            });
          }
        } else if (highlight !== "none") {
          const bounds = geometryBounds(feature.geometry);
          const center = toPx(
            (bounds.min[0] + bounds.max[0]) / 2,
            (bounds.min[1] + bounds.max[1]) / 2,
          );
          labels.push({
            x: center.x,
            y: center.y,
            text,
            fill: hi?.stroke ?? theme.text,
            size: 10,
            anchor: "middle",
          });
        }
      }
    }

    function drawContour(
      group: SVGGElement,
      line: ContourLine,
      color: string,
      dash: string,
      width: number,
      opacity: number,
    ): void {
      if (line.points.length < 2) return;
      const pixels = line.points.map((point) => {
        const px = toPx(point[0], point[1]);
        return `${coordPx(px.x)},${coordPx(px.y)}`;
      });
      group.append(
        svgEl("polyline", {
          points: pixels.join(" "),
          fill: "none",
          stroke: color,
          "stroke-width": width,
          "stroke-dasharray": dash.length > 0 ? dash : undefined,
          "stroke-linejoin": "round",
          "stroke-linecap": "round",
          opacity,
        }),
      );
      const first = toPx(line.points[0]?.[0] ?? 0, line.points[0]?.[1] ?? 0);
      group.append(
        svgEl(
          "text",
          {
            x: first.x + 3,
            y: first.y - 3,
            fill: color,
            "font-family": theme.mono,
            "font-size": 8,
            opacity: 0.9,
          },
          [fmt(line.level, 1)],
        ),
      );
    }

    function drawStage(): void {
      const solver = state.solver;
      if (!solver) return;
      stage.clear();
      const gridLayer = layer("grid");
      const tileLayer = layer("tiles");
      const heatLayer = layer("heat");
      const contourLayer = layer("contours");
      const shapeLayer = layer("shapes");
      const overlayLayer = layer("overlay");
      const markerLayer = layer("markers");
      const labelLayer = layer("labels");
      if (!clipped.has("labels")) {
        labelLayer.setAttribute("pointer-events", "none");
        clipped.add("labels");
      }
      const box = worldBox();
      const q = state.query;

      /* Grid, world border and plain 2-D coordinate labels. */
      if (gridLayer.childElementCount === 0) {
        for (let x = WORLD.min[0]; x <= WORLD.max[0]; x += GRID_STEP) {
          const top = toPx(x, WORLD.max[1]);
          const bottom = toPx(x, WORLD.min[1]);
          gridLayer.append(
            svgEl("line", {
              x1: top.x,
              y1: top.y,
              x2: bottom.x,
              y2: bottom.y,
              stroke: theme.grid,
              "stroke-width": 1,
            }),
          );
          if (x % (GRID_STEP * 2) === 0) {
            gridLayer.append(
              svgEl(
                "text",
                {
                  x: bottom.x,
                  y: bottom.y + 14,
                  "text-anchor": "middle",
                  fill: theme.muted,
                  "font-family": theme.mono,
                  "font-size": 9,
                },
                [String(x)],
              ),
            );
          }
        }
        for (let y = WORLD.min[1]; y <= WORLD.max[1]; y += GRID_STEP) {
          const left = toPx(WORLD.min[0], y);
          const right = toPx(WORLD.max[0], y);
          gridLayer.append(
            svgEl("line", {
              x1: left.x,
              y1: left.y,
              x2: right.x,
              y2: right.y,
              stroke: theme.grid,
              "stroke-width": 1,
            }),
          );
          if (y % (GRID_STEP * 2) === 0) {
            gridLayer.append(
              svgEl(
                "text",
                {
                  x: left.x - 6,
                  y: left.y,
                  "text-anchor": "end",
                  "dominant-baseline": "middle",
                  fill: theme.muted,
                  "font-family": theme.mono,
                  "font-size": 9,
                },
                [String(y)],
              ),
            );
          }
        }
        gridLayer.append(
          svgEl("rect", {
            x: box.x,
            y: box.y,
            width: box.width,
            height: box.height,
            fill: "none",
            stroke: theme.line,
            "stroke-width": 1.2,
          }),
        );
      }

      /* Real geohash / Hilbert tile keys and cells. */
      if (state.tileMode !== "none" && state.tiles.length > 0) {
        const queryTileKey = q ? tileAt(q.point)?.key : undefined;
        const hoverTileKey = state.hover ? tileAt(state.hover)?.key : undefined;
        const probeKey = state.probe?.current?.key;
        const visited = new Set((state.probe?.history ?? []).map((entry) => entry.tile.key));
        for (const tile of state.tiles) {
          const a = toPx(tile.bounds.min[0], tile.bounds.max[1]);
          const b = toPx(tile.bounds.max[0], tile.bounds.min[1]);
          const x = Math.min(a.x, b.x);
          const y = Math.min(a.y, b.y);
          const width = Math.abs(b.x - a.x);
          const height = Math.abs(b.y - a.y);
          const isQuery = tile.key === queryTileKey;
          const isHover = tile.key === hoverTileKey;
          const isProbe = tile.key === probeKey;
          const isVisited = visited.has(tile.key);
          tileLayer.append(
            svgEl("rect", {
              x,
              y,
              width: Math.max(0.5, width),
              height: Math.max(0.5, height),
              fill: isProbe
                ? "rgba(232,121,249,0.24)"
                : isQuery
                  ? "rgba(255,180,84,0.17)"
                  : isHover
                    ? "rgba(76,194,255,0.16)"
                    : isVisited
                      ? "rgba(76,194,255,0.07)"
                      : "rgba(76,194,255,0.025)",
              stroke: isProbe
                ? "#e879f9"
                : isQuery
                  ? theme.hot
                  : isHover
                    ? theme.accent
                    : theme.grid,
              "stroke-width": isProbe ? 2 : isQuery || isHover ? 1.3 : 0.6,
              "stroke-opacity": 0.85,
            }),
          );
          tileLayer.append(
            svgEl(
              "text",
              {
                x: x + width / 2,
                y: y + height / 2,
                "text-anchor": "middle",
                "dominant-baseline": "middle",
                fill: isProbe ? "#f5d0fe" : isQuery ? theme.hot : isHover ? theme.accent : theme.muted,
                "font-family": theme.mono,
                "font-size": 8.5,
                opacity: isProbe || isQuery || isHover ? 1 : 0.65,
              },
              [tile.label],
            ),
          );
        }
      }

      /* DEM heat cells (real RasterDem.cell values, heatColor normalisation). */
      const dem = solver.dem;
      if (dem) {
        const span = dem.max - dem.min || 1;
        for (let row = 0; row < dem.height; row += 1) {
          for (let col = 0; col < dem.width; col += 1) {
            const x = dem.origin[0] + col * dem.cellSize;
            const y = dem.origin[1] + row * dem.cellSize;
            const a = toPx(x, y + dem.cellSize);
            const b = toPx(x + dem.cellSize, y);
            const value = dem.cell(col, row);
            const fill = heatColor((value - dem.min) / span);
            heatLayer.append(
              svgEl("rect", {
                x: Math.min(a.x, b.x),
                y: Math.min(a.y, b.y),
                width: Math.max(0.5, Math.abs(b.x - a.x)),
                height: Math.max(0.5, Math.abs(b.y - a.y)),
                fill,
                "fill-opacity": 0.55,
                stroke: "none",
                "shape-rendering": "crispEdges",
              }),
            );
          }
        }
      }

      /* Real TIN / DEM contours. */
      const contours = state.contours;
      if (contours) {
        for (const line of contours.tin) {
          drawContour(contourLayer, line, "#ffd166", "", 1.5, 0.92);
        }
        for (const entry of contours.dem) {
          for (const line of entry.lines) {
            drawContour(contourLayer, line, theme.bad, "4 3", 1.15, 0.75);
          }
        }
      }

      /* Features, layer by layer. Highlighted features are redrawn above their layer mates. */
      const focus = buildFocus();
      const labels: LabelSpec[] = [];
      const names = solver.layerNames();
      names.forEach((name, index) => {
        const layerApi = solver.layer(name);
        if (!layerApi) return;
        const style = styleForLayer(name, index);
        const entries = layerApi.toArray().map((feature) => ({
          feature,
          highlight: highlightFor(name, feature.id, focus),
        }));
        for (const highlightedPass of [false, true]) {
          for (const entry of entries) {
            const isHighlighted = entry.highlight !== "none";
            if (isHighlighted !== highlightedPass) continue;
            drawFeature(
              shapeLayer,
              entry.feature,
              style,
              entry.highlight,
              focus.any && entry.highlight === "none",
              labels,
            );
          }
        }
      });

      /* Overlay arrangement faces. */
      const overlay = state.overlay;
      if (overlay) {
        const names = solver.layerNames();
        const styleA = styleForLayer(overlay.layerA, names.indexOf(overlay.layerA));
        const styleB = styleForLayer(overlay.layerB, names.indexOf(overlay.layerB));
        for (const face of overlay.result.faces) {
          const inA = face.featuresA.length > 0;
          const inB = face.featuresB.length > 0;
          const d = polygonPath([face.ring, ...face.holes]);
          if (d.length === 0) continue;
          overlayLayer.append(
            svgEl("path", {
              d,
              fill: inA && inB ? theme.hot : inA ? styleA.color : styleB.color,
              "fill-opacity": inA && inB ? 0.42 : 0.25,
              "fill-rule": "evenodd",
              stroke: inA && inB ? theme.hot : theme.muted,
              "stroke-width": 1.15,
              "stroke-opacity": 0.9,
              "pointer-events": "none",
            }),
          );
        }
        for (const face of overlay.result.faces) {
          const center = toPx(
            (face.ring.reduce((min, p) => Math.min(min, p[0]), Infinity) +
              face.ring.reduce((max, p) => Math.max(max, p[0]), -Infinity)) /
              2,
            (face.ring.reduce((min, p) => Math.min(min, p[1]), Infinity) +
              face.ring.reduce((max, p) => Math.max(max, p[1]), -Infinity)) /
              2,
          );
          overlayLayer.append(
            svgEl(
              "text",
              {
                x: center.x,
                y: center.y,
                "text-anchor": "middle",
                "dominant-baseline": "middle",
                fill: theme.text,
                "font-family": theme.mono,
                "font-size": 9,
                opacity: 0.85,
              },
              [
                `${face.featuresA.length > 0 ? "A" : "–"}${face.featuresB.length > 0 ? "B" : "–"} ${fmt(face.area)}`,
              ],
            ),
          );
        }
      }

      /* Query crosshair and radius circle (drawing around real within() results). */
      if (q) {
        const center = toPx(q.point[0], q.point[1]);
        if (state.radius > 0) {
          const unitX = Math.abs(toPx(1, 0).x - toPx(0, 0).x);
          const unitY = Math.abs(toPx(0, 1).y - toPx(0, 0).y);
          markerLayer.append(
            svgEl("ellipse", {
              cx: center.x,
              cy: center.y,
              rx: state.radius * unitX,
              ry: state.radius * unitY,
              fill: "rgba(76,194,255,0.06)",
              stroke: theme.accent,
              "stroke-width": 1.3,
              "stroke-dasharray": "6 4",
            }),
          );
        }
        markerLayer.append(
          svgEl("line", {
            x1: center.x - 11,
            y1: center.y,
            x2: center.x + 11,
            y2: center.y,
            stroke: theme.text,
            "stroke-width": 1.4,
          }),
          svgEl("line", {
            x1: center.x,
            y1: center.y - 11,
            x2: center.x,
            y2: center.y + 11,
            stroke: theme.text,
            "stroke-width": 1.4,
          }),
          svgEl("circle", {
            cx: center.x,
            cy: center.y,
            r: 3.4,
            fill: theme.text,
            stroke: "#0b121a",
            "stroke-width": 1.2,
          }),
        );
      }

      /* Labels and query badge. */
      for (const label of labels) {
        labelLayer.append(
          svgEl(
            "text",
            {
              x: label.x,
              y: label.y,
              "text-anchor": label.anchor,
              "dominant-baseline": "middle",
              fill: label.fill,
              "font-family": theme.mono,
              "font-size": label.size,
              opacity: 0.95,
            },
            [label.text],
          ),
        );
      }
      if (q) {
        const bits = [
          `at ${q.featuresAt.length}`,
          `nearest ${q.nearest[0] ? fmt(q.nearest[0].distance) : "—"}`,
          `within ${q.within.length} @ r=${fmt(q.radius)}`,
        ];
        if (q.elevation !== undefined) bits.push(`elev ${fmt(q.elevation)}`);
        if (q.slope) bits.push(`slope ${fmt((q.slope.slope * 180) / Math.PI)}°`);
        const text = bits.join(" · ");
        const x = box.x + 8;
        const y = box.y + 8;
        const bannerWidth = Math.min(box.width - 16, text.length * 6.2 + 16);
        labelLayer.append(
          svgEl("rect", {
            x,
            y,
            width: bannerWidth,
            height: 22,
            rx: 5,
            fill: "#0d141d",
            "fill-opacity": 0.88,
            stroke: theme.line,
            "stroke-width": 1,
          }),
          svgEl(
            "text",
            {
              x: x + 8,
              y: y + 15,
              fill: theme.text,
              "font-family": theme.mono,
              "font-size": 10,
            },
            [text],
          ),
        );
      }
    }

    function render(): void {
      if (!state.solver) return;
      if (state.contours === null) state.contours = collectContours();
      updatePanels();
      drawStage();
    }

    /* ---------------------------------------------------------------------- */
    /* Stage event handlers                                                   */
    /* ---------------------------------------------------------------------- */

    function onStageClick(event: MouseEvent): void {
      const world = eventToWorld(event);
      if (!world) return;
      runQuery([world.x, world.y]);
    }

    function onPointerMove(event: MouseEvent): void {
      if (state.tileMode === "none" || !state.solver) return;
      const world = eventToWorld(event);
      if (!world) return;
      const point = clampPoint([world.x, world.y]);
      const tile = tileAt(point);
      if (!tile || tile.key === state.hoverKey) return;
      state.hover = point;
      state.hoverKey = tile.key;
      render();
    }

    function onPointerLeave(): void {
      if (state.hover === null && state.hoverKey === null) return;
      state.hover = null;
      state.hoverKey = null;
      if (state.tileMode !== "none") render();
    }

    stage.svg.addEventListener("click", onStageClick);
    stage.svg.addEventListener("pointermove", onPointerMove);
    stage.svg.addEventListener("pointerleave", onPointerLeave);
    wb.addCleanup(() => {
      stage.svg.removeEventListener("click", onStageClick);
      stage.svg.removeEventListener("pointermove", onPointerMove);
      stage.svg.removeEventListener("pointerleave", onPointerLeave);
    });

    /* Query / probe table rows are clickable to select the real feature. */
    wb.inspector.tableHost.addEventListener("click", (event) => {
      const element = event.target instanceof Element ? event.target : null;
      const row = element?.closest<HTMLTableRowElement>("tr[data-row-id]");
      if (!row) return;
      const raw = row.getAttribute("data-row-id") ?? "";
      const parts = raw.split("|");
      if (parts[0] !== "q" || parts.length < 4) return;
      const layerName = parts[2] ?? "";
      const id = parts.slice(3).join("|");
      selectFeature(layerName, id, parts[1] ?? "table");
    });

    /* ---------------------------------------------------------------------- */
    /* Start                                                                  */
    /* ---------------------------------------------------------------------- */

    loadPreset(PRESETS[0].id);

    return {
      dispose() {
        ticker?.stop();
        wb.dispose();
        state.solver = null;
      },
    };
  },
};
