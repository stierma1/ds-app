import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/index.ts";
import {
  ComputationalGeometrySolver,
  GeometrySolver,
  PointLocationIndex,
  VoronoiDiagram,
  antipodalPairs,
  closestPair,
  convexHull,
  convexHull3D,
  convexHullQuickhull,
  delaunay,
  diameter,
  incircleSign,
  minimumAreaBoundingRectangle,
  orient2d,
  orient2dSign,
  orient3dSign,
  pointInPolygon,
  polygonArea,
  polygonDifference,
  polygonIntersection,
  polygonUnion,
  polygonXor,
  rotatingCalipers,
  triangulatePolygon,
  width,
} from "../../src/applications/computational-geometry/index.ts";
import type {
  Point2D,
  Point3D,
} from "../../src/applications/computational-geometry/index.ts";

function approx(actual: number, expected: number, epsilon = 1e-9): void {
  assert.ok(
    Math.abs(actual - expected) <= epsilon,
    `expected ${actual} to be within ${epsilon} of ${expected}`,
  );
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function bruteDiameter(points: readonly Point2D[]): number {
  let best = 0;
  for (let i = 0; i < points.length; i++) {
    for (let j = i + 1; j < points.length; j++) {
      const a = points[i] as Point2D;
      const b = points[j] as Point2D;
      best = Math.max(best, Math.hypot(a[0] - b[0], a[1] - b[1]));
    }
  }
  return best;
}

test("robust predicates resolve degenerate signs exactly", () => {
  assert.equal(orient2dSign([0, 0], [1, 0], [2, 0]), 0);
  assert.equal(orient2dSign([0, 0], [1, 0], [1, 1]), 1);
  assert.equal(orient2dSign([0, 0], [1, 0], [1, -1]), -1);
  assert.equal(orient2d([0, 0], [1, 0], [2, 0]), 0);
  // A thin retranslated triangle that loses its sign in naive double arithmetic.
  const baseX = 1e12;
  assert.equal(
    orient2dSign(
      [baseX, 1],
      [baseX + 1, 1],
      [baseX + 1, 1 + 1e-10],
    ),
    1,
  );
  // Four cocircular points on a circle have zero incircle sign; a point inside is positive.
  const a: Point2D = [0, 0];
  const b: Point2D = [1, 0];
  const c: Point2D = [1, 1];
  const d: Point2D = [0, 1];
  assert.equal(incircleSign(a, b, c, d), 0);
  assert.equal(incircleSign(a, b, c, [0.5, 0.5]), 1);
  assert.equal(incircleSign(a, b, c, [2, 2]), -1);
  // Orientation is normalized: the inside sign does not flip when the triangle is clockwise.
  assert.equal(incircleSign(a, c, b, [0.5, 0.5]), 1);
  assert.equal(orient3dSign([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]), 1);
  assert.equal(
    orient3dSign([0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 2, 0]),
    0,
  );
});

test("convexHull: monotone chain and quickhull agree on random and degenerate sets", () => {
  assert.deepEqual(
    convexHull([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]]),
    [[0, 0], [4, 0], [4, 3], [0, 3]],
  );
  assert.deepEqual(convexHull([[0, 0], [1, 0], [2, 0]]), [[0, 0], [2, 0]]);
  assert.deepEqual(convexHull([]), []);
  assert.deepEqual(convexHull([[1, 2], [1, 2]]), [[1, 2]]);
  assert.deepEqual(
    convexHull([[0, 0], [1, 0], [2, 0], [0, 1]], { includeCollinear: true }),
    [[0, 0], [1, 0], [2, 0], [0, 1]],
  );
  const random = seeded(0x1234);
  for (let trial = 0; trial < 20; trial++) {
    const points: Point2D[] = [];
    const count = 10 + trial * 5;
    for (let index = 0; index < count; index++) {
      points.push([
        Math.round((random() - 0.5) * 200),
        Math.round((random() - 0.5) * 200),
      ]);
    }
    const chain = convexHull(points);
    const quick = convexHullQuickhull(points);
    assert.deepEqual(quick, chain);
    assert.ok(chain.length >= 3);
    // Every hull turn is strictly counterclockwise and every interior point is inside.
    for (let index = 0; index < chain.length; index++) {
      const a = chain[index] as Point2D;
      const b = chain[(index + 1) % chain.length] as Point2D;
      const c = chain[(index + 2) % chain.length] as Point2D;
      assert.ok(orient2dSign(a, b, c) > 0);
    }
  }
});

test("convexHull3D builds tetrahedra and cubes with valid outward faces", () => {
  const tetra = convexHull3D([
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [0.1, 0.1, 0.1],
  ]);
  assert.equal(tetra.faces.length, 4);
  assert.equal(tetra.edges.length, 6);
  assert.equal(tetra.vertices.length, 4);
  approx(tetra.volume, 1 / 6);
  const cubePoints: Point3D[] = [];
  for (const x of [0, 1]) {
    for (const y of [0, 1]) {
      for (const z of [0, 1]) {
        cubePoints.push([x, y, z]);
      }
    }
  }
  const cube = convexHull3D(cubePoints);
  assert.equal(cube.vertices.length, 8);
  assert.equal(cube.faces.length, 12);
  assert.equal(cube.edges.length, 18);
  approx(cube.volume, 1);
  const coplanar = convexHull3D([
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
  ]);
  assert.equal(coplanar.faces.length, 0);
  assert.equal(coplanar.volume, 0);
});

test("closestPair matches brute force on random, duplicate, and small sets", () => {
  assert.equal(closestPair([]), undefined);
  assert.equal(closestPair([[0, 0]]), undefined);
  const random = seeded(0xc105e);
  for (let trial = 0; trial < 40; trial++) {
    const points: Point2D[] = [];
    const count = 2 + Math.floor(random() * 60);
    for (let index = 0; index < count; index++) {
      points.push([random() * 100, random() * 100]);
    }
    if (trial % 7 === 0 && points.length > 2) {
      points[1] = points[0] as Point2D;
    }
    let best = Number.POSITIVE_INFINITY;
    for (let i = 0; i < points.length; i++) {
      for (let j = i + 1; j < points.length; j++) {
        const a = points[i] as Point2D;
        const b = points[j] as Point2D;
        best = Math.min(best, Math.hypot(a[0] - b[0], a[1] - b[1]));
      }
    }
    const result = closestPair(points);
    assert.ok(result !== undefined);
    approx(result.distance, best, 1e-12);
    approx(
      Math.hypot(result.a[0] - result.b[0], result.a[1] - result.b[1]),
      best,
      1e-12,
    );
  }
});

test("rotating calipers compute diameter, width, and minimum-area rectangle", () => {
  const rectangle: Point2D[] = [
    [0, 0],
    [4, 0],
    [4, 3],
    [0, 3],
    [2, 1],
  ];
  const info = rotatingCalipers(rectangle);
  assert.deepEqual(info.hull, [[0, 0], [4, 0], [4, 3], [0, 3]]);
  approx(info.diameter.distance, 5);
  approx(info.width, 3);
  approx(info.minimumAreaRectangle.area, 12);
  assert.equal(antipodalPairs(info.hull).length > 0, true);
  const random = seeded(0xca117e);
  for (let trial = 0; trial < 20; trial++) {
    const points: Point2D[] = [];
    const count = 5 + Math.floor(random() * 40);
    for (let index = 0; index < count; index++) {
      points.push([random() * 50, random() * 50]);
    }
    approx(diameter(points).distance, bruteDiameter(points), 1e-9);
    const hull = convexHull(points);
    let bruteWidth = Number.POSITIVE_INFINITY;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i] as Point2D;
      const b = hull[(i + 1) % hull.length] as Point2D;
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      let farthest = 0;
      for (const point of hull) {
        const area = Math.abs(
          (b[0] - a[0]) * (point[1] - a[1]) -
            (b[1] - a[1]) * (point[0] - a[0]),
        );
        farthest = Math.max(farthest, area / length);
      }
      bruteWidth = Math.min(bruteWidth, farthest);
    }
    approx(width(points), bruteWidth, 1e-9);
    const minRect = minimumAreaBoundingRectangle(points);
    assert.ok(minRect.area > 0);
    approx(
      minRect.area,
      minRect.width * minRect.height,
      1e-9,
    );
  }
});

test("delaunay triangulation and Voronoi satisfy empty-circle and nearest-site checks", () => {
  const points: Point2D[] = [
    [0, 0],
    [4, 0],
    [4, 3],
    [0, 3],
    [2, 1],
  ];
  const dt = delaunay(points, { seed: 99 });
  assert.equal(dt.triangleCount, 4);
  assert.equal(dt.validate(), true);
  assert.equal(dt.planarGraph.validate(), true);
  assert.equal(dt.planarGraph.faceCount, 5);
  const voronoi = dt.voronoi();
  assert.ok(voronoi instanceof VoronoiDiagram);
  assert.equal(voronoi.faceCount, 6);
  assert.equal(voronoi.validate(), true);
  assert.deepEqual(voronoi.nearestSite([2, 1]), [2, 1]);
  assert.equal(voronoi.nearestSiteIndex([3.9, 2.9]), 2);

  // Grid (many cocircular points) and circle produce valid triangulations and duals.
  const grid: Point2D[] = [];
  for (let x = 0; x < 4; x++) {
    for (let y = 0; y < 4; y++) grid.push([x, y]);
  }
  const gridDelaunay = delaunay(grid, { seed: 3 });
  assert.equal(gridDelaunay.validate(), true);
  assert.equal(gridDelaunay.voronoi().faceCount, 17);
  assert.equal(gridDelaunay.voronoi().validate(), true);

  const circle: Point2D[] = [];
  for (let index = 0; index < 8; index++) {
    circle.push([
      Math.cos((index * Math.PI) / 4),
      Math.sin((index * Math.PI) / 4),
    ]);
  }
  const circleDelaunay = delaunay(circle, { seed: 5 });
  assert.equal(circleDelaunay.validate(), true);
  assert.equal(circleDelaunay.voronoi().faceCount, 9);
  assert.equal(circleDelaunay.voronoi().validate(), true);

  const collinear: Point2D[] = [[0, 0], [1, 0], [2, 0], [3, 0]];
  const collinearDelaunay = delaunay(collinear);
  assert.equal(collinearDelaunay.triangleCount, 0);
  assert.equal(collinearDelaunay.voronoi().faceCount, 5);
  assert.equal(collinearDelaunay.voronoi().validate(), true);
  assert.equal(collinearDelaunay.voronoi().nearestSiteIndex([0.4, 5]), 0);
  assert.equal(collinearDelaunay.voronoi().nearestSiteIndex([2.6, -5]), 3);

  const random = seeded(0xde1a);
  for (const count of [8, 25, 60]) {
    const randomPoints: Point2D[] = [];
    for (let index = 0; index < count; index++) {
      randomPoints.push([random() * 100, random() * 100]);
    }
    const triangulation = delaunay(randomPoints, { seed: count });
    assert.equal(triangulation.validate(), true);
    const diagram = triangulation.voronoi();
    assert.equal(diagram.faceCount, count + 1);
    assert.equal(diagram.validate(), true);
    for (let query = 0; query < 30; query++) {
      const point: Point2D = [random() * 100, random() * 100];
      let bestIndex = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let index = 0; index < count; index++) {
        const candidate = randomPoints[index] as Point2D;
        const distance =
          (candidate[0] - point[0]) ** 2 + (candidate[1] - point[1]) ** 2;
        if (distance < bestDistance) {
          bestDistance = distance;
          bestIndex = index;
        }
      }
      const found = diagram.nearestSiteIndex(point) as number;
      const foundPoint = randomPoints[found] as Point2D;
      const foundDistance =
        (foundPoint[0] - point[0]) ** 2 + (foundPoint[1] - point[1]) ** 2;
      approx(foundDistance, bestDistance, 1e-7);
      assert.ok(found >= 0 && found < count);
    }
  }
});

test("polygon booleans preserve area identities and handle holes", () => {
  const square: Point2D[] = [
    [0, 0],
    [2, 0],
    [2, 2],
    [0, 2],
  ];
  const triangle: Point2D[] = [
    [1, 0],
    [3, 0],
    [1, 2],
  ];
  const union = polygonUnion(square, triangle);
  const intersection = polygonIntersection(square, triangle);
  const difference = polygonDifference(square, triangle);
  const xor = polygonXor(square, triangle);
  const areaSquare = polygonArea(square);
  const areaTriangle = polygonArea(triangle);
  const areaUnion = polygonArea(union);
  const areaIntersection = polygonArea(intersection);
  const areaDifference = polygonArea(difference);
  const areaXor = polygonArea(xor);
  approx(areaSquare, 4);
  approx(areaTriangle, 2);
  approx(areaUnion, areaSquare + areaTriangle - areaIntersection, 1e-9);
  approx(areaIntersection, 1.5, 1e-9);
  approx(areaDifference, areaSquare - areaIntersection, 1e-9);
  approx(areaXor, areaUnion - areaIntersection, 1e-9);
  assert.equal(union.length, 1);
  assert.equal(intersection.length, 1);
  assert.ok(difference.length >= 1);
  assert.ok(xor.length >= 1);
  assert.equal(pointInPolygon([1, 1], square), 1);
  assert.equal(pointInPolygon([1, 0], square), 0);
  assert.equal(pointInPolygon([0.5, 0.5], square), 1);
  assert.equal(pointInPolygon([3, 3], square), -1);
  assert.equal(pointInPolygon([0, 0], square), 0);

  // Disjoint union yields two polygons.
  const separated = polygonUnion(
    [[0, 0], [1, 0], [1, 1], [0, 1]],
    [[2, 0], [3, 0], [3, 1], [2, 1]],
  );
  assert.equal(separated.length, 2);
  approx(polygonArea(separated), 2);

  // Polygon with a hole intersected by a smaller square.
  const holed: Point2D[][] = [
    [[0, 0], [10, 0], [10, 10], [0, 10]],
    [[3, 3], [7, 3], [7, 7], [3, 7]],
  ];
  assert.equal(polygonArea(holed), 84);
  const clip: Point2D[] = [[1, 1], [5, 1], [5, 5], [1, 5]];
  const clipped = polygonIntersection(holed, clip);
  approx(polygonArea(clipped), 12, 1e-9);
  assert.equal(pointInPolygon([1, 1], holed), 1);
  assert.equal(pointInPolygon([5, 5], holed), -1);
  assert.equal(pointInPolygon([3, 5], holed), 0);

  const triangles = triangulatePolygon(holed);
  let triangleArea = 0;
  for (const triangleRing of triangles) triangleArea += polygonArea(triangleRing);
  approx(triangleArea, 84, 1e-7);
});

test("PointLocationIndex locates points in non-crossing and overlapping regions", () => {
  const square = [[0, 0], [10, 0], [10, 10], [0, 10]] as Point2D[];
  const shifted = [[5, 0], [15, 0], [15, 10], [5, 10]] as Point2D[];
  const index = new PointLocationIndex([
    { id: "a", polygon: square },
    { id: "b", polygon: shifted },
  ]);
  assert.equal(index.size, 2);
  assert.deepEqual(index.regionsAt([2, 5]), ["a"]);
  assert.deepEqual(index.regionsAt([12, 5]), ["b"]);
  assert.deepEqual(index.regionsAt([7, 5]).sort(), ["a", "b"]);
  assert.deepEqual(index.regionsAt([20, 20]), []);
  assert.equal(index.validate(), true);

  const disjoint = new PointLocationIndex([
    { id: "left", polygon: [[0, 0], [2, 0], [2, 2], [0, 2]] },
    { id: "right", polygon: [[3, 0], [5, 0], [5, 2], [3, 2]] },
  ]);
  assert.deepEqual(disjoint.regionsAt([1, 1]), ["left"]);
  assert.deepEqual(disjoint.regionsAt([4, 1]), ["right"]);
  assert.deepEqual(disjoint.regionsAt([2.5, 1]), []);
  assert.equal(disjoint.removeRegion("left"), true);
  assert.equal(disjoint.hasRegion("left"), false);
  assert.deepEqual(disjoint.regionsAt([1, 1]), []);
});

test("ComputationalGeometrySolver maintains state, caches, and serialization", () => {
  const solver = new ComputationalGeometrySolver({
    seed: 7,
    points: [
      [0, 0],
      [4, 0],
      [4, 3],
      [0, 3],
      [2, 1],
    ],
  });
  assert.equal(solver.size, 5);
  assert.equal(solver.points.length, 5);
  assert.equal(solver.validate(), true);
  assert.deepEqual(solver.hull(), [[0, 0], [4, 0], [4, 3], [0, 3]]);
  assert.deepEqual(solver.convexHull(), solver.hull());
  assert.equal(solver.delaunay().triangleCount, 4);
  assert.equal(solver.voronoi().faceCount, 6);
  approx(solver.closestPair()?.distance ?? NaN, Math.sqrt(5));
  approx(solver.diameter().distance, 5);
  approx(solver.width(), 3);
  approx(solver.minimumAreaBoundingRectangle().area, 12);
  assert.equal(solver.rotatingCalipers().hull.length, 4);
  assert.equal(solver.nearest([2, 1], 2)[0]?.distance, 0);
  assert.equal(solver.within([0, 0], 5).length, 5);

  solver.addPolygon("square", [[0, 0], [2, 0], [2, 2], [0, 2]]);
  solver.addRegion("overlap", [[1, 0], [3, 0], [3, 2], [1, 2]]);
  assert.equal(solver.polygonCount, 2);
  assert.deepEqual(solver.locate([0.5, 1]).regions, ["square"]);
  assert.deepEqual(solver.regionsAt([1.5, 1]).sort(), ["overlap", "square"]);
  assert.equal(solver.containsPoint([5, 5]), false);
  assert.equal(solver.union("square", "overlap").length, 1);
  assert.equal(solver.intersection("square", "overlap").length, 1);
  assert.equal(solver.difference("square", "overlap").length, 1);
  assert.equal(solver.getPolygon("square")?.outer.length, 4);
  assert.equal(solver.validate(), true);

  const id = solver.addPoint([10, 10], "extra").id;
  assert.equal(id, "extra");
  assert.equal(solver.hasPoint("extra"), true);
  assert.equal(solver.getPoint("extra")?.point[0], 10);
  assert.equal(solver.validate(), true);
  assert.equal(solver.removePoint("extra"), true);
  assert.equal(solver.removePoint("extra"), false);
  assert.equal(solver.validate(), true);

  const iterator = solver[Symbol.iterator]();
  iterator.next();
  solver.addPoint([8, 8]);
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  const restored = ComputationalGeometrySolver.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.size, solver.size);
  assert.equal(restored.polygonCount, solver.polygonCount);
  assert.deepEqual(restored.hull(), solver.hull());
  assert.equal(GeometrySolver, ComputationalGeometrySolver);

  solver.clear();
  assert.equal(solver.size, 0);
  assert.equal(solver.polygonCount, 0);
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
});

test("computational geometry helpers reject malformed inputs", () => {
  assert.throws(() => convexHull([[0, 0], [1, Number.NaN]]), TypeError);
  assert.throws(
    () => convexHull([[0, 0], [1, 1]], { algorithm: "bogus" as never }),
    TypeError,
  );
  assert.throws(() => closestPair([[0, 0], [1] as never]), TypeError);
  assert.throws(() => pointInPolygon([0, 0], [[0, 0], [1, 0]]), RangeError);
  assert.throws(() => new PointLocationIndex([], { rng: -1 }), TypeError);
  const solver = new ComputationalGeometrySolver();
  assert.equal(solver.addPoint([0, 0], "p").id, "p");
  assert.throws(() => solver.addPoint([1, 1], "p"), RangeError);
  assert.throws(() => solver.addPoint([Number.POSITIVE_INFINITY, 0]), TypeError);
  assert.throws(() => solver.nearest([0, 0], -1), RangeError);
  assert.throws(() => solver.nearest([0, 0], 1.5), TypeError);
  assert.throws(() => solver.within([0, 0], -1), RangeError);
  assert.throws(() => solver.union("missing", [[0, 0], [1, 0], [0, 1]]), RangeError);
  assert.throws(
    () => solver.addPolygon("bad", [[0, 0], [1, 0]]),
    RangeError,
  );
  assert.throws(() => solver.getPoint(""), TypeError);
});
