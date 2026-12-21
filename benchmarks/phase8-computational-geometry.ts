import {
  ComputationalGeometrySolver,
  closestPair,
  convexHull,
  delaunay,
  polygonIntersection,
  polygonUnion,
  rotatingCalipers,
} from "../src/applications/computational-geometry/index.ts";
import type { Point2D } from "../src/applications/computational-geometry/index.ts";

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

const pointCount = Number(process.argv[2] ?? 5_000);
const random = seeded(0x0a09);

console.log(
  `Computational geometry benchmark: ${pointCount} points (${process.argv[3] ?? 500} Voronoi sites)`,
);
const points: Point2D[] = [];
for (let index = 0; index < pointCount; index++) {
  points.push([random() * 1000, random() * 1000]);
}

let hull: Point2D[] = [];
const hullMs = milliseconds(() => {
  hull = convexHull(points);
});
console.log(
  `monotone-chain hull: ${pointCount} points -> ${hull.length} vertices in ${hullMs.toFixed(1)} ms`,
);
const quickMs = milliseconds(() => {
  convexHull(points, { algorithm: "quickhull" });
});
console.log(`quickhull hull: ${quickMs.toFixed(1)} ms`);

const calipersMs = milliseconds(() => {
  rotatingCalipers(points);
});
console.log(`rotating calipers: ${calipersMs.toFixed(1)} ms`);

const closestMs = milliseconds(() => {
  closestPair(points);
});
console.log(`closest pair: ${closestMs.toFixed(1)} ms`);

let triangulation: ReturnType<typeof delaunay> | undefined;
const delaunayMs = milliseconds(() => {
  triangulation = delaunay(points, { seed: 9 });
});
const dt = triangulation as ReturnType<typeof delaunay>;
console.log(
  `Delaunay: ${pointCount} points -> ${dt.triangleCount} triangles in ${delaunayMs.toFixed(
    1,
  )} ms, valid=${dt.validate()}`,
);

const voronoiSites = Math.min(pointCount, Number(process.argv[3] ?? 500));
let voronoiMs = 0;
const voronoiPoints = points.slice(0, voronoiSites);
const voronoiTriangulation = delaunay(voronoiPoints, { seed: 9 });
let voronoiFaceCount = 0;
voronoiMs = milliseconds(() => {
  voronoiFaceCount = voronoiTriangulation.voronoi().faceCount;
});
console.log(
  `Voronoi dual: ${voronoiSites} sites -> ${voronoiFaceCount} faces in ${voronoiMs.toFixed(1)} ms`,
);

const queryCount = 10_000;
const nearestSolver = new ComputationalGeometrySolver({ seed: 11 });
for (const point of points.slice(0, Math.min(pointCount, 2_000))) {
  nearestSolver.addPoint(point);
}
let nearestChecksum = 0;
const nearestMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    nearestChecksum += nearestSolver.nearest(
      [random() * 1000, random() * 1000],
      3,
    ).length;
  }
});
console.log(
  `kd-tree k-nearest (k=3): ${queryCount.toLocaleString("en-US")} queries in ${nearestMs.toFixed(
    1,
  )} ms (results=${nearestChecksum.toLocaleString("en-US")})`,
);

const square: Point2D[] = [
  [0, 0],
  [40, 0],
  [40, 40],
  [0, 40],
];
const triangle: Point2D[] = [
  [20, 0],
  [60, 0],
  [20, 40],
];
let unionArea = 0;
const booleanMs = milliseconds(() => {
  for (let repeat = 0; repeat < 100; repeat++) {
    unionArea += polygonUnion(square, triangle).length;
    unionArea += polygonIntersection(square, triangle).length;
  }
});
console.log(
  `polygon booleans: 200 operations in ${booleanMs.toFixed(1)} ms (checksum ${unionArea})`,
);
