import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/index.ts";
import {
  CornerStitchedPlane,
  LayoutSolver,
  LayoutRectangle,
  StaticLayoutIndex,
  StaticPointLocator,
  buildStaticPointLocator,
  findClosePairs,
  findCrossLayerPairs,
} from "../../src/applications/layout/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomInt(random: () => number, limit: number): number {
  return Math.floor(random() * limit);
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

function overlapsPositive(a: Box, b: Box): boolean {
  return (
    a.x < b.x + b.w &&
    a.x + a.w > b.x &&
    a.y < b.y + b.h &&
    a.y + a.h > b.y
  );
}

function intersectsClosed(a: Box, b: Box): boolean {
  return (
    a.x <= b.x + b.w &&
    a.x + a.w >= b.x &&
    a.y <= b.y + b.h &&
    a.y + a.h >= b.y
  );
}

function containsHalfOpen(box: Box, x: number, y: number): boolean {
  return x >= box.x && x < box.x + box.w && y >= box.y && y < box.y + box.h;
}

function gap1d(a0: number, a1: number, b0: number, b1: number): number {
  if (a1 < b0) return b0 - a1;
  if (b1 < a0) return a0 - b1;
  return 0;
}

function boxDistance(a: Box, b: Box): number {
  return Math.hypot(
    gap1d(a.x, a.x + a.w, b.x, b.x + b.w),
    gap1d(a.y, a.y + a.h, b.y, b.y + b.h),
  );
}

function tileBox(tile: { x: number; y: number; width: number; height: number }): Box {
  return { x: tile.x, y: tile.y, w: tile.width, h: tile.height };
}

test("A4 example: corner-stitched plane insert, locate, neighbors, validate", () => {
  const metal1 = new CornerStitchedPlane();
  const a = metal1.insert({ x: 0, y: 0, w: 10, h: 4 });
  const b = metal1.insert({ x: 12, y: 0, w: 6, h: 4 });
  assert.equal(metal1.locate(5, 2), a);
  const between = metal1.locate(11, 2);
  assert.ok(between !== undefined);
  assert.equal(between.solid, false);
  assert.equal(metal1.locate(13, 2), b);
  const right = metal1.neighbors(a, "right");
  assert.equal(right.length, 1);
  assert.equal(right[0]?.solid, false);
  assert.equal(right[0]?.x0, 10);
  assert.equal(right[0]?.x1, 12);
  const left = metal1.neighbors(a, "left");
  assert.equal(left.length, 1);
  assert.equal(left[0]?.solid, false);
  assert.equal(metal1.validate(), true);
  assert.equal(metal1.size, 2);
  assert.deepEqual(metal1.toArray(), [a, b]);
  assert.equal(metal1.tileCount > 0, true);
});

test("corner-stitched plane matches brute force through random edits", () => {
  const random = seeded(0xa401);
  for (let trial = 0; trial < 8; trial++) {
    const plane = new CornerStitchedPlane();
    const model: Box[] = [];
    const handleFor = new Map<LayoutRectangle, Box>();
    for (let step = 0; step < 220; step++) {
      const op = random();
      if (op < 0.62 || model.length === 0) {
        const rect: Box = {
          x: randomInt(random, 28) - 9,
          y: randomInt(random, 28) - 9,
          w: 1 + randomInt(random, 6),
          h: 1 + randomInt(random, 6),
        };
        if (model.some((other) => overlapsPositive(other, rect))) {
          assert.throws(() => plane.insert(rect), RangeError);
        } else {
          const handle = plane.insert(rect);
          model.push(rect);
          handleFor.set(handle, rect);
        }
      } else {
        const index = randomInt(random, model.length);
        const rect = model[index] as Box;
        const entry = [...handleFor.entries()].find(([, box]) => box === rect);
        assert.ok(entry);
        assert.equal(plane.remove(entry[0]), true);
        assert.equal(plane.remove(entry[0]), false);
        handleFor.delete(entry[0]);
        model.splice(index, 1);
      }
      assert.equal(
        plane.validate(),
        true,
        `trial ${trial} step ${step}: ${plane.validate()}`,
      );
      if (step % 4 === 0) {
        for (let query = 0; query < 8; query++) {
          const x = randomInt(random, 40) - 14 + random();
          const y = randomInt(random, 40) - 14 + random();
          const expected = model.find((box) => containsHalfOpen(box, x, y));
          const found = plane.locate(x, y);
          if (expected === undefined) {
            assert.equal(found?.solid ?? false, false);
          } else {
            assert.equal(found?.solid, true);
            assert.ok(found !== undefined && found.solid);
            assert.deepEqual(
              { x: found.x, y: found.y, w: found.width, h: found.height },
              expected,
            );
          }
        }
        const window: Box = {
          x: randomInt(random, 28) - 9,
          y: randomInt(random, 28) - 9,
          w: 1 + randomInt(random, 10),
          h: 1 + randomInt(random, 10),
        };
        const closedExpected = model
          .filter((box) => intersectsClosed(box, window))
          .map((box) => `${box.x},${box.y},${box.w},${box.h}`)
          .sort();
        const closedFound = plane
          .shapesInWindow(window)
          .map((tile) => `${tile.x},${tile.y},${tile.width},${tile.height}`)
          .sort();
        assert.deepEqual(closedFound, closedExpected);
        // Every neighbor on each side touches that side positively and the side is covered.
        for (const [handle, box] of handleFor) {
          for (const side of ["right", "left", "top", "bottom"] as const) {
            const neighbors = plane.neighbors(handle, side);
            const allTiles = plane.tiles().map(tileBox);
            const expectedNeighbors = allTiles
              .filter((tile) => {
                if (side === "right") {
                  return tile.x === box.x + box.w && tile.y < box.y + box.h && tile.y + tile.h > box.y;
                }
                if (side === "left") {
                  return tile.x + tile.w === box.x && tile.y < box.y + box.h && tile.y + tile.h > box.y;
                }
                if (side === "top") {
                  return tile.y === box.y + box.h && tile.x < box.x + box.w && tile.x + tile.w > box.x;
                }
                return tile.y + tile.h === box.y && tile.x < box.x + box.w && tile.x + tile.w > box.x;
              })
              .map((tile) => `${tile.x},${tile.y},${tile.w},${tile.h}`)
              .sort();
            const got = neighbors
              .map(tileBox)
              .map((tile) => `${tile.x},${tile.y},${tile.w},${tile.h}`)
              .sort();
            assert.deepEqual(got, expectedNeighbors);
          }
        }
      }
    }
  }
});

test("corner-stitched plane handles fixed bounds, expansion, clear, and serialization", () => {
  const fixed = new CornerStitchedPlane({
    bounds: { x0: 0, y0: 0, x1: 10, y1: 10 },
  });
  fixed.insert({ x: 1, y: 1, w: 2, h: 2 });
  assert.throws(() => fixed.insert({ x: 9, y: 9, w: 2, h: 2 }), RangeError);
  assert.throws(() => fixed.insert({ x: 2, y: 2, w: 1, h: 1 }), RangeError);
  assert.throws(() => fixed.insert({ x: 0, y: 0, w: 0, h: 1 }), RangeError);
  assert.throws(() => fixed.insert({ x: 0, y: 0, w: Number.NaN, h: 1 }), TypeError);
  assert.throws(
    () => new CornerStitchedPlane({ bounds: { x0: 1, y0: 0, x1: 1, y1: 2 } }),
    RangeError,
  );
  assert.equal(fixed.validate(), true);

  const growing = new CornerStitchedPlane();
  const first = growing.insert({ x: 0, y: 0, w: 2, h: 2 });
  const before = growing.bounds;
  assert.ok(before !== undefined);
  const far = growing.insert({ x: 100, y: -50, w: 4, h: 4 });
  assert.equal(growing.locate(1, 1), first);
  assert.equal(growing.locate(101, -49), far);
  assert.ok(growing.bounds !== undefined && growing.bounds.x0 < 0);
  assert.equal(growing.validate(), true);

  const serialized = growing.serialize();
  const restored = CornerStitchedPlane.deserialize(serialized);
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.toArray().map((rect) => [rect.x, rect.y, rect.width, rect.height]),
    [
      [0, 0, 2, 2],
      [100, -50, 4, 4],
    ],
  );
  assert.throws(
    () => CornerStitchedPlane.deserialize({ type: "Wrong", version: 1 }),
    TypeError,
  );

  const iterator = growing[Symbol.iterator]();
  assert.equal(iterator.next().done, false);
  growing.clear();
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(growing.size, 0);
  assert.equal(growing.isEmpty(), true);
  assert.equal(growing.validate(), true);
  assert.equal(growing.locate(0, 0), undefined);
});

test("static layout index packs STR tree and answers closed window and nearest queries", () => {
  const plane = new CornerStitchedPlane();
  const a = plane.insert({ x: 0, y: 0, w: 4, h: 4 });
  const b = plane.insert({ x: 10, y: 0, w: 4, h: 4 });
  const c = plane.insert({ x: 0, y: 10, w: 4, h: 4 });
  const index = new StaticLayoutIndex(plane.toArray());
  assert.equal(index.size, 3);
  assert.equal(index.validate(), true);
  assert.deepEqual(index.window({ x: 4, y: 0, w: 6, h: 4 }), [a, b]);
  assert.deepEqual(index.window({ x: 5, y: 1, w: 1, h: 1 }), []);
  assert.equal(index.search({ min: [2, 2], max: [12, 12] }).length, 3);
  const nearest = index.nearest({ x: 5, y: 2 }, 1);
  assert.equal(nearest[0]?.value, a);
  assert.equal(nearest[0]?.distance, 1);
  assert.equal(index.nearest({ x: 5, y: 2 }, 0).length, 0);
  assert.equal(index.window({ x: 8, y: 8, w: 3, h: 3 }).includes(c), false);
  assert.throws(() => index.window({ x: 0, y: 0, w: 0, h: 1 }), RangeError);
});

test("solver layers, edits, static index invalidation, validation, and serialization", () => {
  const solver = new LayoutSolver({ layers: ["metal1", "metal2"] });
  assert.deepEqual(solver.layerNames(), ["metal1", "metal2"]);
  const a = solver.insert({ x: 0, y: 0, w: 10, h: 4 }, { layer: "metal1" });
  const b = solver.insert({ x: 12, y: 0, w: 6, h: 4 }, { layer: "metal1" });
  const c = solver.insert({ x: 0, y: 0, w: 10, h: 4 }, { layer: "metal2" });
  assert.equal(solver.size, 3);
  assert.equal(solver.locate(5, 2, "metal1"), a);
  assert.equal(solver.locate(5, 2, "metal2"), c);
  assert.equal(solver.locateRectangle(13, 2, "metal1"), b);
  assert.equal(solver.locateRectangle(11, 2, "metal1"), undefined);
  assert.equal(solver.locateAll(5, 2).length, 2);
  assert.equal(solver.neighbors(a, "right").length, 1);
  assert.deepEqual(solver.staticWindow({ x: 11, y: 0, w: 2, h: 2 }, "metal1"), [b]);
  assert.equal(solver.staticIndex("metal1").validate(), true);
  assert.equal(solver.validate(), true);

  // Mutating the layer invalidates the static index and it rebuilds on the next query.
  const d = solver.insert({ x: 10, y: 0, w: 1, h: 4 }, "metal1");
  assert.deepEqual(solver.staticWindow({ x: 10.2, y: 0, w: 0.5, h: 1 }, "metal1"), [d]);
  assert.equal(solver.validate(), true);

  assert.equal(solver.remove(d), true);
  assert.equal(solver.remove(d), false);
  assert.deepEqual(solver.staticWindow({ x: 0, y: 0, w: 20, h: 4 }, "metal1"), [a, b]);
  assert.equal(solver.window({ x: 0, y: 0, w: 10, h: 4 }, { layer: "metal1" }).length > 0, true);
  assert.deepEqual(
    solver.shapesInWindow({ x: 11, y: 0, w: 2, h: 2 }, "metal1"),
    [b],
  );

  solver.addLayer("poly");
  assert.equal(solver.hasLayer("poly"), true);
  assert.throws(() => solver.addLayer("poly"), RangeError);
  solver.insert({ x: 40, y: 40, w: 2, h: 2 }, { layer: "poly" });
  assert.equal(solver.plane("poly")?.size, 1);
  assert.throws(() => solver.staticIndex("missing"), RangeError);
  assert.equal(solver.locate(0, 0, "missing"), undefined);
  assert.deepEqual(solver.window({ x: 0, y: 0, w: 1, h: 1 }, "missing"), []);
  assert.equal(solver.validate(), true);

  const serialized = solver.serialize();
  const restored = LayoutSolver.deserialize(serialized);
  assert.equal(restored.validate(), true);
  assert.equal(restored.size, solver.size);
  assert.deepEqual(restored.layerNames(), ["metal1", "metal2", "poly"]);
  assert.deepEqual(
    restored.toArray().map((rect) => [rect.x, rect.y, rect.width, rect.height]),
    solver.toArray().map((rect) => [rect.x, rect.y, rect.width, rect.height]),
  );
  assert.throws(() => LayoutSolver.deserialize({ type: "LayoutSolver", version: 1 }), TypeError);

  const iterator = solver[Symbol.iterator]();
  assert.equal(iterator.next().done, false);
  solver.clear();
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(solver.size, 0);
  assert.equal(solver.validate(), true);
  assert.equal(solver.plane("metal1")?.size, 0);
});

test("solver spacing checks match brute-force distances across layers", () => {
  const random = seeded(0xa405);
  const solver = new LayoutSolver({ layers: ["m1", "m2"] });
  const layerBoxes: Record<string, Array<[LayoutRectangle, Box]>> = { m1: [], m2: [] };
  for (const layer of ["m1", "m2"]) {
    for (let index = 0; index < 70; index++) {
      const box: Box = {
        x: randomInt(random, 30),
        y: randomInt(random, 30),
        w: 1 + randomInt(random, 4),
        h: 1 + randomInt(random, 4),
      };
      if (layerBoxes[layer]!.some(([, other]) => overlapsPositive(other, box))) {
        continue;
      }
      const handle = solver.insert(box, { layer });
      layerBoxes[layer]!.push([handle, box]);
    }
  }
  for (const spacing of [0, 1.5, 4]) {
    for (const layer of ["m1", "m2"]) {
      const items = layerBoxes[layer]!;
      const expected: string[] = [];
      for (let i = 0; i < items.length; i++) {
        for (let j = i + 1; j < items.length; j++) {
          const [a, ab] = items[i]!;
          const [b, bb] = items[j]!;
          if (boxDistance(ab, bb) <= spacing) {
            expected.push(`${Math.min(a.id, b.id)}-${Math.max(a.id, b.id)}`);
          }
        }
      }
      expected.sort();
      const got = solver
        .checkSpacing(layer, spacing)
        .map((pair) => `${Math.min(pair.a.id, pair.b.id)}-${Math.max(pair.a.id, pair.b.id)}`)
        .sort();
      assert.deepEqual(got, expected, `${layer} spacing ${spacing}`);
      for (const pair of solver.checkSpacing(layer, spacing)) {
        assert.ok(pair.distance <= spacing);
      }
    }
    const aItems = layerBoxes.m1!;
    const bItems = layerBoxes.m2!;
    const expectedCross: string[] = [];
    for (const [a, ab] of aItems) {
      for (const [b, bb] of bItems) {
        if (boxDistance(ab, bb) <= spacing) {
          expectedCross.push(`${a.id}-${b.id}`);
        }
      }
    }
    expectedCross.sort();
    const gotCross = solver
      .checkSpacingBetween("m1", "m2", spacing)
      .map((pair) => `${pair.a.id}-${pair.b.id}`)
      .sort();
    assert.deepEqual(gotCross, expectedCross, `cross spacing ${spacing}`);
  }
  // Direct helper sanity checks.
  const items = solver.plane("m1")!.toArray();
  assert.deepEqual(
    findCrossLayerPairs(items, solver.plane("m2")!.toArray(), { spacing: 0 }).length,
    solver.checkSpacingBetween("m1", "m2", 0).length,
  );
  assert.throws(() => findClosePairs(items, { spacing: -1 }), RangeError);
  assert.throws(() => findClosePairs(items, { spacing: Number.NaN }), TypeError);
  assert.equal(solver.validate(), true);
});

test("static point locator handles arbitrary simple polygons and 45-degree edges", () => {
  const shapes = [
    { id: "square", value: 1, points: [[0, 0], [4, 0], [4, 4], [0, 4]] as const },
    { id: "triangle", value: 2, points: [[10, 0], [14, 0], [12, 4]] as const },
    { id: "diamond", value: 3, points: [[20, 5], [25, 10], [20, 15], [15, 10]] as const },
  ];
  const locator = new StaticPointLocator(shapes);
  assert.equal(locator.size, 3);
  assert.equal(locator.validate(), true);
  assert.equal(locator.locate(1, 1)?.id, "square");
  assert.equal(locator.locate(5, 1), undefined);
  assert.equal(locator.locate(11, 1)?.id, "triangle");
  assert.equal(locator.locate(10, 3.9), undefined);
  assert.equal(locator.locate(12, 2)?.id, "triangle");
  assert.equal(locator.locate(20, 10)?.id, "diamond");
  assert.equal(locator.locate(17, 10)?.id, "diamond");
  assert.equal(locator.locate(12, 4.5), undefined);
  assert.equal(buildStaticPointLocator(shapes).locate(1, 1)?.value, 1);

  // Random points against a brute-force ray-casting reference on all three polygons.
  const random = seeded(0xa407);
  const reference = (points: ReadonlyArray<readonly [number, number]>, x: number, y: number): boolean => {
    let inside = false;
    for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
      const [xi, yi] = points[i]!;
      const [xj, yj] = points[j]!;
      const crosses = yi > y !== yj > y;
      if (crosses && x < xi + ((y - yi) * (xj - xi)) / (yj - yi)) {
        inside = !inside;
      }
    }
    return inside;
  };
  for (let query = 0; query < 300; query++) {
    const x = random() * 27 - 1;
    const y = random() * 17 - 1;
    const expected = shapes.find((shape) => reference(shape.points, x, y));
    // Skip points within a small boundary tolerance of a polygon edge to avoid attribution ties.
    const nearEdge = shapes.some((shape) => {
      for (let i = 0; i < shape.points.length; i++) {
        const [ax, ay] = shape.points[i]!;
        const [bx, by] = shape.points[(i + 1) % shape.points.length]!;
        const len = Math.hypot(bx - ax, by - ay);
        const area = Math.abs((bx - ax) * (y - ay) - (by - ay) * (x - ax));
        if (area / len < 1e-6) return true;
      }
      return false;
    });
    if (nearEdge) continue;
    assert.equal(locator.locate(x, y)?.id, expected?.id, `${x},${y}`);
  }

  assert.throws(
    () => new StaticPointLocator([{ points: [[0, 0], [1, 0]] }]),
    TypeError,
  );
  assert.throws(
    () => new StaticPointLocator([{ points: [[0, 0], [1, 0], [2, 0]] }]),
    RangeError,
  );
  assert.throws(
    () =>
      new StaticPointLocator([
        { points: [[0, 0], [4, 4], [4, 0], [0, 4]] },
      ]),
    RangeError,
  );
  // A fixed internal segment crossing is rejected by the Part 16 map builder.
  assert.throws(
    () =>
      new StaticPointLocator([
        { points: [[0, 0], [2, 0], [2, 2], [0, 2]] },
        { points: [[1, -1], [3, -1], [3, 1], [1, 1]] },
      ]),
    RangeError,
  );
});
