import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/index.ts";
import {
  Dem,
  FeatureLayer,
  GisSolver,
  HilbertKeyStore,
  RasterDem,
  Terrain,
  geohashDecode,
  geohashEncode,
  hilbertCellBounds,
  hilbertDecode,
  hilbertIndex,
  hilbertKeyForPoint,
  overlayPolygonLayers,
} from "../../src/applications/gis/index.ts";
import type {
  Feature,
  FeatureInput,
  Point2D,
} from "../../src/applications/gis/index.ts";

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

function pointFeature(id: string, x: number, y: number): FeatureInput {
  return {
    id,
    geometry: { type: "Point", coordinates: [x, y] },
    properties: { id },
  };
}

function rectangleRing(
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): Point2D[] {
  return [
    [minX, minY],
    [maxX, minY],
    [maxX, maxY],
    [minX, maxY],
    [minX, minY],
  ];
}

test("Hilbert curve round trips and stays local", () => {
  for (const bits of [1, 2, 4, 8]) {
    const scale = 2 ** bits;
    for (let y = 0; y < scale; y++) {
      for (let x = 0; x < scale; x++) {
        const d = hilbertIndex(x, y, bits);
        assert.deepEqual(hilbertDecode(d, bits), [x, y]);
      }
    }
  }
  const bits = 6;
  const start = hilbertIndex(10, 12, bits);
  const next = hilbertIndex(11, 12, bits);
  assert.equal(next - start, 1n);

  const bounds = { min: [0, 0] as Point2D, max: [100, 100] as Point2D };
  const key = hilbertKeyForPoint([25, 75], bounds, 8);
  assert.ok(key >= 0n && key < 65536n);
  const cell = hilbertCellBounds(key, bounds, 8);
  assert.ok(cell.min[0] <= 25 && 25 <= cell.max[0] + 1e-9);
  assert.ok(cell.min[1] <= 75 && 75 <= cell.max[1] + 1e-9);
  assert.equal(hilbertCellBounds(hilbertKeyForPoint([25, 75], bounds, 8), bounds, 8).min[0], cell.min[0]);
  assert.throws(() => hilbertIndex(-1, 0, 4), RangeError);
  assert.throws(() => hilbertDecode(256n, 4), RangeError);
});

test("geohash encodes, decodes, and rejects invalid coordinates", () => {
  const hash = geohashEncode([10.40744, 57.64911], 11);
  assert.equal(hash, "u4pruydqqvj");
  const decoded = geohashDecode(hash);
  assert.equal(decoded.precision, 11);
  assert.ok(decoded.bounds.min[0] <= 10.40744 && 10.40744 <= decoded.bounds.max[0]);
  assert.ok(decoded.bounds.min[1] <= 57.64911 && 57.64911 <= decoded.bounds.max[1]);
  assert.throws(() => geohashEncode([200, 0]), RangeError);
  assert.throws(() => geohashDecode("!!!!"), RangeError);
});

test("HilbertKeyStore window matches brute force and serializes", () => {
  const random = seeded(0x0707);
  const bounds = { min: [0, 0] as Point2D, max: [64, 64] as Point2D };
  const store = new HilbertKeyStore<number>({ bounds, bits: 6, order: 4 });
  const points: Array<{ point: Point2D; value: number }> = [];
  for (let index = 0; index < 300; index++) {
    const point: Point2D = [random() * 64, random() * 64];
    const value = index;
    store.insert(point, value);
    points.push({ point, value });
  }
  assert.equal(store.size, 300);
  assert.equal(store.validate(), true);
  const queries = [
    { min: [10, 10] as Point2D, max: [30, 30] as Point2D },
    { min: [0, 0] as Point2D, max: [64, 64] as Point2D },
    { min: [2, 50] as Point2D, max: [4, 52] as Point2D },
  ];
  for (const query of queries) {
    const expected = points
      .filter(
        ({ point }) =>
          point[0] >= query.min[0] &&
          point[0] <= query.max[0] &&
          point[1] >= query.min[1] &&
          point[1] <= query.max[1],
      )
      .map(({ value }) => value)
      .sort((a, b) => a - b);
    const actual = store.window(query).slice().sort((a, b) => a - b);
    assert.deepEqual(actual, expected);
  }
  assert.ok(store.blockTransfers > 0);
  const restored = HilbertKeyStore.deserialize<number>(store.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.toArray().slice().sort((a, b) => a - b),
    store.toArray().slice().sort((a, b) => a - b),
  );
  const victim = points[10] as { point: Point2D; value: number };
  assert.equal(store.delete(victim.point, victim.value), true);
  assert.equal(store.size, 299);
  assert.equal(store.delete(victim.point, victim.value), false);
});

test("FeatureLayer exact window, nearest, within, and GeoJSON", () => {
  const layer = FeatureLayer.fromGeoJSON({
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        id: "p1",
        properties: { kind: "poi" },
        geometry: { type: "Point", coordinates: [0, 0] },
      },
      {
        type: "Feature",
        id: "p2",
        properties: { kind: "poi" },
        geometry: { type: "Point", coordinates: [5, 0] },
      },
      {
        type: "Feature",
        id: "road",
        properties: { kind: "road" },
        geometry: {
          type: "LineString",
          coordinates: [[-2, 1], [8, 1]],
        },
      },
      {
        type: "Feature",
        id: "parcel",
        properties: { kind: "polygon" },
        geometry: {
          type: "Polygon",
          coordinates: [rectangleRing(10, 10, 14, 14)],
        },
      },
    ],
  });
  assert.equal(layer.size, 4);
  assert.equal(layer.validate(), true);

  const window = { min: [9, 9] as Point2D, max: [11, 11] as Point2D };
  assert.deepEqual(layer.search(window).map((feature) => feature.id), ["parcel"]);
  const bboxOnly = layer.search(window, { exact: false });
  assert.ok(bboxOnly.some((feature) => feature.id === "parcel"));

  const nearest = layer.nearest([0, 0], 2);
  assert.equal(nearest.length, 2);
  assert.equal(nearest[0]?.feature.id, "p1");
  assert.equal(nearest[0]?.distance, 0);
  assert.ok(Math.abs((nearest[1]?.distance ?? 0) - 1) < 1e-9);
  assert.equal(nearest[1]?.feature.id, "road");

  const within = layer.within([0.5, 0.5], 1);
  assert.deepEqual(within.map((entry) => entry.feature.id), ["road", "p1"]);
  assert.deepEqual(layer.containsPoint([12, 12]).map((feature) => feature.id), ["parcel"]);
  assert.deepEqual(layer.containsPoint([0, 0]).map((feature) => feature.id), ["p1"]);

  const restored = FeatureLayer.deserialize(layer.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.size, 4);
  assert.deepEqual(restored.search(window).map((feature) => feature.id), ["parcel"]);
  assert.equal(restored.toGeoJSON().features.length, 4);

  const first = layer.add(pointFeature("new", 1, 1));
  assert.equal(first.id, "new");
  assert.equal(layer.size, 5);
  assert.equal(layer.delete("new"), true);
  assert.equal(layer.size, 4);
  assert.equal(layer.validate(), true);
});

test("FeatureLayer dynamic R*-tree and static STR index stay synchronized", () => {
  const random = seeded(0x0708);
  const layer = new FeatureLayer({ index: "rstar", maxEntries: 4 });
  const model: Feature[] = [];
  for (let step = 0; step < 120; step++) {
    if (model.length === 0 || random() < 0.65) {
      const id = `f${step}`;
      const feature = layer.add(pointFeature(id, random() * 50, random() * 50));
      model.push(feature);
    } else {
      const index = Math.floor(random() * model.length);
      const feature = model[index] as Feature;
      layer.delete(feature.id);
      model.splice(index, 1);
    }
    if (step % 17 === 0) {
      assert.equal(layer.validate(), true);
    }
  }
  const query = { min: [10, 10] as Point2D, max: [30, 30] as Point2D };
  const expected = model
    .filter((feature) => {
      const point = (feature.geometry as { coordinates: Point2D }).coordinates;
      return (
        point[0] >= query.min[0] &&
        point[0] <= query.max[0] &&
        point[1] >= query.min[1] &&
        point[1] <= query.max[1]
      );
    })
    .map((feature) => feature.id)
    .sort();
  const actual = layer.search(query).map((feature) => feature.id).sort();
  assert.deepEqual(actual, expected);
  assert.equal(layer.validate(), true);

  const staticLayer = new FeatureLayer({ index: "str", maxEntries: 4 });
  for (let index = 0; index < 30; index++) {
    staticLayer.add(pointFeature(`s${index}`, index, index % 7));
  }
  const before = staticLayer.search({ min: [0, 0], max: [5, 5] }).length;
  staticLayer.add(pointFeature("extra", 1, 1));
  assert.equal(staticLayer.indexNeedsRebuild, true);
  const after = staticLayer.search({ min: [0, 0], max: [5, 5] }).length;
  assert.equal(after, before + 1);
  assert.equal(staticLayer.validate(), true);
});

test("FeatureLayer quadtree/linear point layers and fail-fast iteration", () => {
  const bounds = { min: [0, 0] as Point2D, max: [16, 16] as Point2D };
  for (const index of ["quadtree", "linear"] as const) {
    const layer = new FeatureLayer({ index, bounds, maxDepth: 8 });
    const model: Array<{ id: string; point: Point2D }> = [];
    for (let step = 0; step < 25; step++) {
      const point: Point2D = [step % 16, (step * 3) % 16];
      layer.add(pointFeature(`p${step}`, point[0], point[1]));
      model.push({ id: `p${step}`, point });
    }
    assert.equal(layer.requiresPoints, true);
    assert.equal(layer.validate(), true);
    const query = { min: [4, 4] as Point2D, max: [6, 6] as Point2D };
    const expectedHits = model
      .filter(({ point }) =>
        point[0] >= query.min[0] && point[0] <= query.max[0] &&
        point[1] >= query.min[1] && point[1] <= query.max[1]
      )
      .map(({ id }) => id)
      .sort();
    const hits = layer.search(query).map((feature) => feature.id).sort();
    assert.deepEqual(hits, expectedHits);
    const nearestExpected = model
      .map(({ id, point }) => ({
        id,
        distance: Math.hypot(point[0] - 4, point[1] - 4),
      }))
      .sort((a, b) => a.distance - b.distance)[0] as { id: string };
    assert.equal(layer.nearest([4, 4], 1)[0]?.feature.id, nearestExpected.id);
    assert.throws(() => layer.add(pointFeature("bad", 20, 20)), RangeError);
    assert.throws(
      () =>
        layer.add({
          id: "line",
          geometry: { type: "LineString", coordinates: [[0, 0], [1, 1]] },
        }),
      RangeError,
    );
    const iterator = layer[Symbol.iterator]();
    iterator.next();
    layer.delete("p0");
    assert.throws(() => iterator.next(), ConcurrentModificationError);
  }
});

test("Terrain TIN elevation, slope, contours, validation, and serialization", () => {
  const samples = [
    { x: 0, y: 0, z: 0 },
    { x: 10, y: 0, z: 20 },
    { x: 10, y: 10, z: 50 },
    { x: 0, y: 10, z: 30 },
    { x: 5, y: 5, z: 25 },
  ];
  const terrain = Terrain.fromSamples(samples);
  assert.equal(terrain.sampleCount, 5);
  assert.equal(terrain.triangleCount, 4);
  assert.equal(terrain.validate(), true);
  approx(terrain.elevationAt([0, 0]) as number, 0);
  approx(terrain.elevationAt([10, 10]) as number, 50);
  approx(terrain.elevationAt([5, 5]) as number, 25);
  approx(terrain.elevationAt([2.5, 0]) as number, 5);
  assert.equal(terrain.elevationAt([20, 20]), undefined);

  const slope = terrain.slopeAt([2.5, 0]);
  assert.ok(slope !== undefined);
  approx(slope.gradient[0], 2, 1e-7);
  approx(slope.gradient[1], 3, 1e-7);

  const lines = terrain.contours(10);
  assert.ok(lines.length > 0);
  assert.ok(lines.some((line) => Math.abs(line.level - 10) < 1e-9));
  for (const line of lines) {
    assert.ok(line.points.length >= 2);
  }
  const exact = terrain.contourAt(25);
  assert.ok(exact.length > 0);

  const restored = Terrain.deserialize(terrain.serialize());
  assert.equal(restored.validate(), true);
  approx(restored.elevationAt([5, 5]) as number, 25);

  const collinear = Terrain.fromSamples([
    { x: 0, y: 0, z: 0 },
    { x: 1, y: 1, z: 1 },
    { x: 2, y: 2, z: 2 },
  ]);
  assert.equal(collinear.triangleCount, 0);
  assert.equal(collinear.elevationAt([1, 1]), undefined);
  assert.equal(collinear.validate(), true);
});

test("RasterDem bilinear elevation, compression, LOD, contours, and serialization", () => {
  const width = 4;
  const height = 4;
  const data: number[] = [];
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      data.push(row * 10 + col);
    }
  }
  const dem = new RasterDem({
    width,
    height,
    data,
    origin: [0, 0],
    cellSize: 1,
    tolerance: 12,
  });
  assert.equal(dem.validate(), true);
  approx(dem.elevationAt([0.5, 0.5]) as number, 0);
  approx(dem.elevationAt([2.5, 2.5]) as number, 22);
  approx(dem.elevationAt([1.0, 1.0]) as number, 5.5);
  assert.equal(dem.elevationAt([-1, 0]), undefined);
  assert.ok(dem.patchCount < dem.size);
  const root = dem.patchAt([2.5, 2.5], 0);
  assert.ok(root !== undefined);
  assert.equal(root?.level, 0);
  const mut = dem.patchAt([2.5, 2.5], 10);
  assert.ok(mut !== undefined);
  const levelValue = dem.elevationAtLevel([2.5, 2.5], 10);
  assert.ok(levelValue !== undefined);
  const lines = dem.contours(5.5);
  assert.ok(lines.length > 0);
  const restored = RasterDem.deserialize(dem.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.toArray(), data);
  const alias = new Dem({ width: 2, height: 2, data: [0, 1, 2, 3], tolerance: 10 });
  assert.equal(alias.patchCount, 1);
  assert.equal(alias.validate(), true);
});

test("Overlay produces joined faces and Euler characteristic", () => {
  const layerA = new FeatureLayer();
  layerA.add({
    id: "a1",
    properties: { zone: "residential", score: 1 },
    geometry: { type: "Polygon", coordinates: [rectangleRing(0, 0, 10, 10)] },
  });
  const layerB = new FeatureLayer();
  layerB.add({
    id: "b1",
    properties: { use: "park", score: 2 },
    geometry: { type: "Polygon", coordinates: [rectangleRing(5, 5, 15, 15)] },
  });
  const result = overlayPolygonLayers(layerA, layerB);
  assert.equal(result.faces.length, 3);
  assert.equal(result.graph.validate(), true);
  assert.equal(result.eulerCharacteristic, 2);
  const totalArea = result.faces.reduce((sum, face) => sum + face.area, 0);
  approx(totalArea, 175, 1e-7);
  const intersection = result.faces.find(
    (face) => face.featuresA.includes("a1") && face.featuresB.includes("b1"),
  );
  assert.ok(intersection !== undefined);
  approx(intersection?.area as number, 25, 1e-7);
  assert.deepEqual(intersection?.attributes, {
    zone: "residential",
    score: 2,
    use: "park",
  });
  const onlyA = result.faces.find((face) => face.featuresA.length === 1 && face.featuresB.length === 0);
  assert.ok(onlyA !== undefined);
  approx(onlyA?.area as number, 75, 1e-7);
  const onlyB = result.faces.find((face) => face.featuresA.length === 0 && face.featuresB.length === 1);
  assert.ok(onlyB !== undefined);
  approx(onlyB?.area as number, 75, 1e-7);
});

test("GisSolver manages layers, queries, terrain, DEM, tiles, overlay, and serialization", () => {
  const solver = new GisSolver({
    index: "rstar",
    maxEntries: 4,
    bounds: { min: [0, 0], max: [100, 100] },
    tileBounds: { min: [0, 0], max: [100, 100] },
    hilbertBits: 8,
  });
  solver.addLayer("roads");
  solver.addLayer("parcels");

  solver.insert({
    id: "r1",
    properties: { name: "Main St" },
    geometry: { type: "LineString", coordinates: [[0, 0], [100, 0]] },
  }, "roads");
  solver.insert({
    id: "h1",
    properties: { name: "Hospital" },
    geometry: { type: "Point", coordinates: [10, 10] },
  }, { layer: "roads" });
  solver.insert({
    id: "p1",
    properties: { zone: "R" },
    geometry: { type: "Polygon", coordinates: [rectangleRing(20, 20, 40, 40)] },
  }, "parcels");

  assert.equal(solver.size, 3);
  assert.equal(solver.hasLayer("roads"), true);
  assert.equal(solver.layerNames().length, 3);
  assert.equal(solver.get("h1")?.id, "h1");
  assert.equal(solver.has("p1"), true);
  assert.equal(solver.validate(), true);

  const nearby = solver.search({ min: [5, 0], max: [15, 15] });
  assert.deepEqual(nearby.map((feature) => feature.id).sort(), ["h1", "r1"]);
  const layerNearby = solver.searchAll({ min: [5, 0], max: [15, 15] }, { layer: "roads" });
  assert.equal(layerNearby.length, 2);
  assert.ok(layerNearby.every((entry) => entry.layer === "roads"));

  const nearest = solver.nearest([10, 10], 2);
  assert.equal(nearest[0]?.feature.id, "h1");
  assert.equal(nearest[0]?.distance, 0);
  assert.equal(nearest[0]?.layer, "roads");
  const within = solver.within([10, 10], 1);
  assert.equal(within[0]?.feature.id, "h1");
  assert.deepEqual(solver.containsPoint([30, 30]).map((feature) => feature.id), ["p1"]);

  const points = new FeatureLayer({ index: "str" });
  points.add(pointFeature("t1", 20, 20));
  points.add(pointFeature("t2", 80, 80));
  assert.equal(solver.addLayer("points", { index: "str" }).size, 0);
  // Re-adding an existing layer must fail.
  assert.throws(() => solver.addLayer("points"), RangeError);
  solver.insert(pointFeature("t1", 20, 20), "points");
  solver.insert(pointFeature("t2", 80, 80), "points");
  assert.equal(solver.tileIndex("points").size, 2);
  const tileHits = solver.tileWindow({ min: [0, 0], max: [30, 30] }, "points");
  assert.deepEqual(tileHits.map((feature) => feature.id), ["t1"]);
  const key = solver.hilbertKey([20, 20], { layer: "points" });
  assert.ok(key >= 0n);
  assert.equal(solver.geohash([10.40744, 57.64911], 11), "u4pruydqqvj");

  solver.buildTerrain([
    { x: 0, y: 0, z: 0 },
    { x: 10, y: 0, z: 10 },
    { x: 0, y: 10, z: 5 },
    { x: 10, y: 10, z: 15 },
  ]);
  assert.equal(solver.terrain?.validate(), true);
  assert.ok(solver.elevationAt([5, 5]) !== undefined);
  assert.ok(solver.slopeAt([2, 2]) !== undefined);
  assert.ok(solver.contours(5).length > 0);

  solver.buildDem({
    width: 2,
    height: 2,
    data: [0, 1, 2, 3],
    tolerance: 5,
  });
  assert.equal(solver.dem?.validate(), true);
  assert.ok(solver.demElevationAt([0.75, 0.75]) !== undefined);
  assert.ok(solver.demPatchAt([0.75, 0.75], 0) !== undefined);
  assert.equal(solver.demContours(1.5).length >= 0, true);

  solver.addLayer("zones");
  solver.insert({
    id: "z1",
    properties: { zone: "R" },
    geometry: { type: "Polygon", coordinates: [rectangleRing(20, 20, 40, 40)] },
  }, "zones");
  const overlay = solver.overlay("parcels", "zones");
  assert.equal(overlay.faces.length, 1);
  assert.deepEqual(overlay.faces[0]?.attributes, { zone: "R" });

  const restored = GisSolver.deserialize(solver.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.size, solver.size);
  assert.equal(restored.layers().length, solver.layers().length);
  assert.equal(restored.terrain?.validate(), true);
  assert.equal(restored.dem?.validate(), true);
  assert.deepEqual(restored.search({ min: [0, 0], max: [100, 100] }).map((f) => f.id).sort(), solver.search({ min: [0, 0], max: [100, 100] }).map((f) => f.id).sort());

  // Direct layer mutations must keep the solver container synchronized.
  const direct = solver.layer("points") as FeatureLayer;
  direct.add(pointFeature("t3", 50, 50));
  assert.equal(solver.size, 7);
  assert.equal(solver.validate(), true);
  assert.equal(solver.delete("t3"), true);
  assert.equal(solver.size, 6);

  const iterator = solver[Symbol.iterator]();
  iterator.next();
  solver.insert(pointFeature("t4", 60, 60), "points");
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  assert.equal(solver.removeLayer("zones"), true);
  assert.equal(solver.removeLayer("zones"), false);
  assert.equal(solver.validate(), true);
  solver.clear();
  assert.equal(solver.size, 0);
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
});

test("GisSolver rejects malformed options and unknown layers", () => {
  assert.throws(() => new GisSolver({ index: "bogus" as never }), TypeError);
  assert.throws(() => new GisSolver({ hilbertBits: 0 }), RangeError);
  assert.throws(() => new GisSolver({ bounds: { min: [2, 0], max: [1, 1] } }), RangeError);
  assert.throws(
    () => new FeatureLayer({ index: "quadtree" }),
    RangeError,
  );
  const solver = new GisSolver();
  assert.throws(() => solver.tileIndex("missing"), RangeError);
  assert.throws(() => solver.overlay("missing", "default"), RangeError);
  assert.deepEqual(solver.tileWindow({ min: [0, 0], max: [1, 1] }, "missing"), []);
  assert.throws(
    () => new RasterDem({ width: 2, height: 2, data: [1, 2, 3] }),
    RangeError,
  );
  assert.throws(
    () => new Terrain({ samples: [{ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 }] }),
    RangeError,
  );
});
