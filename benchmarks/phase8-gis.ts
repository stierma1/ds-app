import {
  FeatureLayer,
  GisSolver,
  HilbertKeyStore,
  RasterDem,
  Terrain,
  overlayPolygonLayers,
} from "../src/applications/gis/index.ts";
import type { Point2D } from "../src/applications/gis/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const pointCount = Number(process.argv[2] ?? 20_000);
const random = seeded(0x0a70);

console.log(`GIS benchmark: ${pointCount} point features`);

const bounds = { min: [0, 0] as Point2D, max: [1000, 1000] as Point2D };
const points: Array<{ point: Point2D; index: number }> = [];
for (let index = 0; index < pointCount; index++) {
  points.push({ point: [random() * 1000, random() * 1000], index });
}

const layer = new FeatureLayer({ index: "str", maxEntries: 16 });
const buildMs = milliseconds(() => {
  for (const { point, index } of points) {
    layer.add({
      id: `p${index}`,
      geometry: { type: "Point", coordinates: point },
      properties: { index, kind: index % 5 },
    });
  }
  layer.build();
});
console.log(
  `STR layer build: ${buildMs.toFixed(1)} ms (${Math.round(
    pointCount / (buildMs / 1000),
  ).toLocaleString("en-US")} features/s), valid=${layer.validate()}`,
);

const queryCount = 20_000;
let windowChecksum = 0;
const windowMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const x = random() * 950;
    const y = random() * 950;
    windowChecksum += layer.search({
      min: [x, y],
      max: [x + 50, y + 50],
    }).length;
  }
});
console.log(
  `exact window: ${queryCount.toLocaleString("en-US")} queries in ${windowMs.toFixed(
    1,
  )} ms (${Math.round(queryCount / (windowMs / 1000)).toLocaleString("en-US")}/s, results=${windowChecksum.toLocaleString("en-US")})`,
);

const nearestCount = 5_000;
let nearestMs = 0;
const nearestStarted = performance.now();
for (let query = 0; query < nearestCount; query++) {
  layer.nearest([random() * 1000, random() * 1000], 5);
}
nearestMs = performance.now() - nearestStarted;
console.log(
  `k-nearest (k=5): ${nearestCount.toLocaleString("en-US")} queries in ${nearestMs.toFixed(
    1,
  )} ms (${Math.round(nearestCount / (nearestMs / 1000)).toLocaleString("en-US")}/s)`,
);

const dynamic = new FeatureLayer({ index: "rstar", maxEntries: 16 });
dynamic.build();
const editCount = 2_000;
const editMs = milliseconds(() => {
  for (let step = 0; step < editCount; step++) {
    dynamic.add({
      id: `d${step}`,
      geometry: { type: "Point", coordinates: [random() * 1000, random() * 1000] },
    });
  }
});
console.log(
  `R*-tree inserts: ${editCount} in ${editMs.toFixed(1)} ms, height=${dynamic.indexStats().height ?? 0}`,
);

const hilbert = new HilbertKeyStore<number>({ bounds, bits: 12, order: 16 });
const tileInsertMs = milliseconds(() => {
  for (const { point, index } of points) {
    hilbert.insert(point, index);
  }
});
console.log(
  `Hilbert B+-tree build: ${tileInsertMs.toFixed(1)} ms, blocks=${hilbert.blockTransfers}`,
);
let tileChecksum = 0;
const tileMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const x = random() * 950;
    const y = random() * 950;
    tileChecksum += hilbert.window({
      min: [x, y],
      max: [x + 50, y + 50],
    }).length;
  }
});
console.log(
  `Hilbert tile window: ${queryCount.toLocaleString("en-US")} queries in ${tileMs.toFixed(
    1,
  )} ms (${Math.round(queryCount / (tileMs / 1000)).toLocaleString("en-US")}/s, results=${tileChecksum.toLocaleString("en-US")})`,
);

const gridSize = 32;
const samples: Array<{ x: number; y: number; z: number }> = [];
for (let y = 0; y < gridSize; y++) {
  for (let x = 0; x < gridSize; x++) {
    samples.push({
      x: x * 10,
      y: y * 10,
      z: 100 + 2 * x + 3 * y + Math.sin(x * 0.3) * 4,
    });
  }
}
let terrain: Terrain | undefined;
const terrainMs = milliseconds(() => {
  terrain = Terrain.fromSamples(samples);
});
const terrainInstance = terrain as Terrain;
console.log(
  `TIN build: ${samples.length} samples in ${terrainMs.toFixed(1)} ms, triangles=${terrainInstance.triangleCount}, valid=${terrainInstance.validate()}`,
);
let elevationChecksum = 0;
const elevationMs = milliseconds(() => {
  for (let query = 0; query < 10_000; query++) {
    elevationChecksum += terrainInstance.elevationAt([
      random() * 310,
      random() * 310,
    ]) ?? 0;
  }
});
console.log(
  `TIN elevation: 10,000 queries in ${elevationMs.toFixed(1)} ms (checksum ${Math.round(elevationChecksum)})`,
);
const contourMs = milliseconds(() => {
  terrainInstance.contours(10);
});
console.log(`TIN contours (step 10): ${contourMs.toFixed(1)} ms`);

const demWidth = 128;
const demHeight = 128;
const demData: number[] = [];
for (let row = 0; row < demHeight; row++) {
  for (let col = 0; col < demWidth; col++) {
    demData.push(100 + Math.sin(col * 0.1) * 10 + Math.cos(row * 0.1) * 8);
  }
}
let dem: RasterDem | undefined;
const demMs = milliseconds(() => {
  dem = new RasterDem({
    width: demWidth,
    height: demHeight,
    data: demData,
    tolerance: 0.5,
  });
});
const demInstance = dem as RasterDem;
console.log(
  `DEM compress: ${demWidth}x${demHeight} in ${demMs.toFixed(1)} ms, patches=${demInstance.patchCount}, valid=${demInstance.validate()}`,
);
const demQueryMs = milliseconds(() => {
  for (let query = 0; query < 100_000; query++) {
    demInstance.elevationAt([random() * demWidth, random() * demHeight]);
  }
});
console.log(
  `DEM bilinear elevation: 100,000 queries in ${demQueryMs.toFixed(1)} ms`,
);

const parcelLayerA = new FeatureLayer();
const parcelLayerB = new FeatureLayer();
const parcelGrid = 4;
for (let row = 0; row < parcelGrid; row++) {
  for (let col = 0; col < parcelGrid; col++) {
    const minX = col * 10;
    const minY = row * 10;
    const ring = [
      [minX, minY],
      [minX + 10, minY],
      [minX + 10, minY + 10],
      [minX, minY + 10],
      [minX, minY],
    ] as const;
    parcelLayerA.add({
      id: `a${row}-${col}`,
      properties: { a: row * parcelGrid + col },
      geometry: { type: "Polygon", coordinates: [ring.map((p) => [...p] as [number, number])] },
    });
    const shifted = [
      [minX + 5, minY + 5],
      [minX + 15, minY + 5],
      [minX + 15, minY + 15],
      [minX + 5, minY + 15],
      [minX + 5, minY + 5],
    ] as const;
    parcelLayerB.add({
      id: `b${row}-${col}`,
      properties: { b: row * parcelGrid + col },
      geometry: { type: "Polygon", coordinates: [shifted.map((p) => [...p] as [number, number])] },
    });
  }
}
let overlayFaceCount = 0;
const overlayMs = milliseconds(() => {
  overlayFaceCount = overlayPolygonLayers(parcelLayerA, parcelLayerB).faces.length;
});
console.log(
  `overlay two ${parcelGrid}x${parcelGrid} parcel grids: ${overlayMs.toFixed(1)} ms, faces=${overlayFaceCount}`,
);

const solver = new GisSolver({
  tileBounds: bounds,
  hilbertBits: 12,
});
const solverMs = milliseconds(() => {
  for (const { point, index } of points.slice(0, Math.min(pointCount, 5000))) {
    solver.insert({
      id: `s${index}`,
      geometry: { type: "Point", coordinates: point },
    });
  }
});
console.log(
  `GIS solver inserts+layer: ${solverMs.toFixed(1)} ms, size=${solver.size}, valid=${solver.validate()}, geohash=${solver.geohash([10.40744, 57.64911], 9)}`,
);
