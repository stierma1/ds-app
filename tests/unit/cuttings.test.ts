import test from "node:test";
import assert from "node:assert/strict";

import {
  buildArrangementLocator,
  buildCutting,
  buildPartitionTree,
  HierarchicalCutting,
  PartitionTree,
} from "../../src/index.ts";
import type {
  Cell,
  Cutting,
  Hyperplane,
  Point,
} from "../../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function cross(a: Point, b: Point, c: Point): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function insideTriangle(point: Point, vertices: readonly Point[]): boolean {
  const [a, b, c] = vertices;
  const d1 = cross(a, b, point);
  const d2 = cross(b, c, point);
  const d3 = cross(c, a, point);
  const tolerance = 1e-6;
  return (
    (d1 >= -tolerance && d2 >= -tolerance && d3 >= -tolerance) ||
    (d1 <= tolerance && d2 <= tolerance && d3 <= tolerance)
  );
}

function side(hyperplane: Hyperplane, point: Point): number {
  let value = -hyperplane.offset;
  for (let axis = 0; axis < point.length; axis++) {
    value += hyperplane.normal[axis] * point[axis];
  }
  return value;
}

function referenceLocation(
  hyperplanes: readonly Hyperplane[],
  point: Point,
): { above: number[]; below: number[]; on: number[] } {
  const result = { above: [] as number[], below: [] as number[], on: [] as number[] };
  for (let index = 0; index < hyperplanes.length; index++) {
    const value = side(hyperplanes[index], point);
    const tolerance = 1e-7;
    if (value > tolerance) {
      result.above.push(index);
    } else if (value < -tolerance) {
      result.below.push(index);
    } else {
      result.on.push(index);
    }
  }
  return result;
}

function randomLines(count: number, seed: number): Hyperplane[] {
  const random = seeded(seed);
  const lines: Hyperplane[] = [];
  for (let index = 0; index < count; index++) {
    const normal: Point = [random() * 2 - 1, random() * 2 - 1];
    if (normal[0] === 0 && normal[1] === 0) {
      lines.push({ normal: [1, 0], offset: random() * 10 - 5 });
    } else {
      lines.push({ normal, offset: random() * 10 - 5 });
    }
  }
  return lines;
}

function assertCuttingValid(cutting: Cutting, hyperplanes: readonly Hyperplane[]): void {
  const limit = hyperplanes.length / cutting.r;
  assert.equal(cutting.validate(), true);
  for (const cell of cutting.cells) {
    assert.ok(cell.crossing.length <= limit);
    let recomputed = 0;
    for (const hyperplane of hyperplanes) {
      let positive = false;
      let negative = false;
      for (const vertex of cell.vertices) {
        const value = side(hyperplane, vertex);
        positive ||= value > 1e-7;
        negative ||= value < -1e-7;
      }
      if (positive && negative) {
        recomputed++;
      }
    }
    assert.equal(recomputed, cell.crossing.length);
  }
}

function samplePointInRegion(cutting: Cutting, random: () => number): Point {
  const vertices = cutting.boundingSimplex;
  const weights = vertices.map(() => random());
  const total = weights.reduce((sum, value) => sum + value, 0);
  const point: number[] = new Array(cutting.dimensions).fill(0);
  for (let index = 0; index < vertices.length; index++) {
    const weight = weights[index] / total;
    for (let axis = 0; axis < cutting.dimensions; axis++) {
      point[axis] += vertices[index][axis] * weight;
    }
  }
  return point;
}

function assertLocateConsistent(cutting: Cutting, point: Point): Cell {
  const cell = cutting.locate(point);
  assert.ok(
    cutting.cells.includes(cell),
    "locate must return a cell owned by the cutting",
  );
  assert.ok(insideTriangle(point, cell.vertices));
  const matches = cutting.cells.filter((candidate) =>
    insideTriangle(point, candidate.vertices));
  assert.equal(cell, matches[0], "boundary ties go to the lowest-index cell");
  return cell;
}

test("documented cutting example stays within the n/r bound", () => {
  const lines: Hyperplane[] = [
    { normal: [1, 0], offset: 0 },
    { normal: [0, 1], offset: 0 },
    { normal: [1, 1], offset: 1 },
    { normal: [1, -1], offset: 0 },
  ];
  const cutting = buildCutting(lines, 2, { dimensions: 2 });
  assert.equal(cutting.dimensions, 2);
  assert.equal(cutting.r, 2);
  assert.ok(
    cutting.cells.every((cell) => cell.crossing.length <= lines.length / 2),
  );
  assert.ok(cutting.locate([0.25, 0.25]).crossing.length <= 2);
  assert.equal(cutting.validate(), true);
  assertCuttingValid(cutting, lines);
});

test("random cuttings satisfy the crossing bound and partition the region", () => {
  for (const [count, r, seed] of [
    [8, 2, 1],
    [20, 2, 2],
    [40, 4, 3],
    [60, 8, 4],
    [30, 30, 5],
  ]) {
    const lines = randomLines(count, seed);
    const cutting = buildCutting(lines, r, { dimensions: 2, rng: seed });
    assertCuttingValid(cutting, lines);
    const random = seeded(seed * 17);
    for (let sample = 0; sample < 80; sample++) {
      const point = samplePointInRegion(cutting, random);
      assertLocateConsistent(cutting, point);
    }
  }
});

test("degenerate parallel, concurrent, and duplicate lines are handled", () => {
  const parallel: Hyperplane[] = [];
  for (let index = 0; index < 12; index++) {
    parallel.push({ normal: [0, 1], offset: index - 6 });
  }
  assertCuttingValid(buildCutting(parallel, 3, { dimensions: 2 }), parallel);

  const concurrent: Hyperplane[] = [];
  for (let index = 0; index < 16; index++) {
    const angle = (Math.PI * index) / 16;
    concurrent.push({ normal: [Math.cos(angle), Math.sin(angle)], offset: 0 });
  }
  assertCuttingValid(buildCutting(concurrent, 2, { dimensions: 2 }), concurrent);

  const duplicates = [
    { normal: [1, 0], offset: 0 },
    { normal: [1, 0], offset: 0 },
    { normal: [0, 1], offset: 0 },
    { normal: [0, 1], offset: 0 },
    { normal: [1, 1], offset: 0 },
  ];
  assertCuttingValid(buildCutting(duplicates, 2, { dimensions: 2 }), duplicates);
});

test("seeded cutting construction is reproducible", () => {
  const lines = randomLines(30, 21);
  const first = buildCutting(lines, 3, { dimensions: 2, rng: 99 });
  const second = buildCutting(lines, 3, { dimensions: 2, rng: 99 });
  assert.equal(first.cells.length, second.cells.length);
  assert.deepEqual(
    first.cells.map((cell) => cell.crossing),
    second.cells.map((cell) => cell.crossing),
  );
});

test("cutting validate detects corruption and overlapping cells", () => {
  const lines = randomLines(12, 7);
  const corrupted = buildCutting(lines, 3, { dimensions: 2, rng: 7 });
  assert.equal(corrupted.validate(), true);
  corrupted.cells[0].crossing.push(0);
  assert.notEqual(corrupted.validate(), true);

  const duplicated = buildCutting(lines, 3, { dimensions: 2, rng: 7 });
  duplicated.cells[1] = {
    vertices: duplicated.cells[0].vertices.map((vertex) => [...vertex]),
    crossing: [...duplicated.cells[0].crossing],
    below: duplicated.cells[0].below,
  };
  assert.notEqual(duplicated.validate(), true);
});

test("arrangement point location matches direct classification", () => {
  const hyperplanes = randomLines(24, 11);
  const locator = buildArrangementLocator(hyperplanes, { dimensions: 2, rng: 5 });
  assert.equal(locator.validate(), true);
  assert.equal(locator.dimensions, 2);
  const random = seeded(0x37);
  for (let sample = 0; sample < 400; sample++) {
    const point: Point = [random() * 20 - 10, random() * 20 - 10];
    assert.deepEqual(locator.locate(point), referenceLocation(hyperplanes, point));
  }
});

test("arrangement location reports points on concurrent lines", () => {
  const hyperplanes: Hyperplane[] = [
    { normal: [1, 0], offset: 0 },
    { normal: [0, 1], offset: 0 },
    { normal: [1, 1], offset: 0 },
    { normal: [1, -1], offset: 0 },
  ];
  const locator = new HierarchicalCutting(hyperplanes, { dimensions: 2, rng: 1 });
  for (const point of [
    [0, 0],
    [1, 0],
    [0, 2],
    [-1, 1],
    [1, -1],
  ]) {
    assert.deepEqual(locator.locate(point), referenceLocation(hyperplanes, point));
  }
  assert.equal(locator.validate(), true);
});

test("partition tree matches a linear scan in two dimensions", () => {
  const random = seeded(0x37_2001);
  const points: Point[] = [];
  for (let index = 0; index < 180; index++) {
    points.push([random() * 40 - 20, random() * 40 - 20]);
  }
  const tree = new PartitionTree(points, { dimensions: 2, leafSize: 5 });
  assert.equal(tree.size, points.length);
  assert.equal(tree.validate(), true);

  for (let trial = 0; trial < 60; trial++) {
    const centre: Point = [random() * 30 - 15, random() * 30 - 15];
    const size = 1 + random() * 8;
    const simplex: Point[] = [
      [centre[0] - size, centre[1] - size],
      [centre[0] + size, centre[1] - size],
      [centre[0], centre[1] + size],
    ];
    const expected = points.filter((point) => insideTriangle(point, simplex));
    const actual = tree.query(simplex);
    assert.equal(actual.length, expected.length);
    assert.equal(tree.count(simplex), expected.length);
    assert.deepEqual(
      [...actual].sort((a, b) => points.indexOf(a) - points.indexOf(b)),
      actual,
    );
  }
  const target = points[0];
  assert.deepEqual(tree.query([target, target, target]), [target]);
  assert.equal(tree.query([[-100, -100], [-99, -100], [-100, -99]]).length, 0);
});

test("partition tree carries values and supports three dimensions", () => {
  const random = seeded(0x37_2002);
  const entries: { point: Point; value: number }[] = [];
  for (let index = 0; index < 120; index++) {
    entries.push({
      point: [random() * 4 - 2, random() * 4 - 2, random() * 4 - 2],
      value: index,
    });
  }
  const tree = buildPartitionTree(entries, { dimensions: 3, leafSize: 4 });
  assert.equal(tree.size, entries.length);
  assert.equal(tree.validate(), true);
  const tetrahedron: Point[] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const found = tree.query(tetrahedron);
  const expected = entries
    .filter(({ point }) =>
      point[0] >= -1e-9 &&
      point[1] >= -1e-9 &&
      point[2] >= -1e-9 &&
      point[0] + point[1] + point[2] <= 1 + 1e-9)
    .map(({ value }) => value);
  assert.deepEqual(found, expected);
  assert.equal(tree.count(tetrahedron), expected.length);
});

test("partition tree validates its structure and rejects bad input", () => {
  const points: Point[] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [2, 2],
    [3, 1],
    [4, 4],
    [5, 3],
    [6, 5],
  ];
  const tree = buildPartitionTree(points, { dimensions: 2, leafSize: 1 });
  assert.equal(tree.validate(), true);

  let node = (tree as unknown as {
    root: {
      indices?: number[];
      left?: unknown;
      right?: unknown;
    };
  }).root;
  while (node.indices === undefined) {
    node = node.left as typeof node;
  }
  node.indices.pop();
  assert.notEqual(tree.validate(), true);

  assert.throws(
    () => new PartitionTree([[0, 0]] as Point[], { dimensions: 3 }),
    TypeError,
  );
  assert.throws(
    () => new PartitionTree([], { dimensions: 1 } as never),
    RangeError,
  );
});

test("small three-dimensional cuttings and arrangements are consistent", () => {
  const random = seeded(3);
  const planes: Hyperplane[] = [];
  for (let index = 0; index < 6; index++) {
    planes.push({
      normal: [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1],
      offset: random() * 4 - 2,
    });
  }
  const cutting = buildCutting(planes, 2, { dimensions: 3, rng: 3 });
  assert.equal(cutting.validate(), true);
  assert.ok(cutting.cells.every((cell) => cell.crossing.length <= 3));

  const locator = buildArrangementLocator(planes, { dimensions: 3, rng: 4 });
  assert.equal(locator.validate(), true);
  for (let sample = 0; sample < 40; sample++) {
    const point: Point = [
      random() * 6 - 3,
      random() * 6 - 3,
      random() * 6 - 3,
    ];
    assert.deepEqual(locator.locate(point), referenceLocation(planes, point));
  }
});
