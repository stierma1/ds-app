import test from "node:test";
import assert from "node:assert/strict";

import {
  buildArrangementLocator,
  buildCutting,
  buildCuttingPartitionTree,
  buildPartitionTree,
  CuttingPartitionTree,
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
    // Cells are exact (symbolic vertices); reported vertices are rounded, so a line passing
    // within rounding distance of a vertex may legitimately count either way.
    let certain = 0;
    let possible = 0;
    for (const hyperplane of hyperplanes) {
      let positive = false;
      let negative = false;
      let maybePositive = false;
      let maybeNegative = false;
      for (const vertex of cell.vertices) {
        const value = side(hyperplane, vertex);
        let magnitude = Math.abs(hyperplane.offset);
        for (let axis = 0; axis < vertex.length; axis++) {
          magnitude += Math.abs(hyperplane.normal[axis] * vertex[axis]);
        }
        const tolerance = 1e-9 * magnitude;
        positive ||= value > tolerance;
        negative ||= value < -tolerance;
        maybePositive ||= value > -tolerance;
        maybeNegative ||= value < tolerance;
      }
      if (positive && negative) {
        certain++;
      }
      if (maybePositive && maybeNegative) {
        possible++;
      }
    }
    assert.ok(certain <= cell.crossing.length && cell.crossing.length <= possible);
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

// ---------------------------------------------------------------------------
// Phase 7 audit regressions.

/** Exact sign of `sum(prod(term))` for doubles, via BigInt; reference for brute-force checks. */
function exactSignOfSum(terms: readonly (readonly number[])[]): number {
  const view = new DataView(new ArrayBuffer(8));
  const decompose = (value: number): [bigint, number] => {
    if (value === 0) {
      return [0n, 0];
    }
    view.setFloat64(0, value);
    const high = view.getUint32(0);
    const low = view.getUint32(4);
    const exponentBits = (high >>> 20) & 0x7ff;
    let mantissa = (BigInt(high & 0xfffff) << 32n) | BigInt(low);
    let exponent = -1074;
    if (exponentBits !== 0) {
      mantissa |= 1n << 52n;
      exponent = exponentBits - 1075;
    }
    return [high >>> 31 ? -mantissa : mantissa, exponent];
  };
  const products = terms.map((term) => {
    let mantissa = 1n;
    let exponent = 0;
    for (const value of term) {
      const [m, e] = decompose(value);
      mantissa *= m;
      exponent += e;
    }
    return [mantissa, exponent] as const;
  });
  let minimum = Number.POSITIVE_INFINITY;
  for (const [mantissa, exponent] of products) {
    if (mantissa !== 0n) {
      minimum = Math.min(minimum, exponent);
    }
  }
  if (minimum === Number.POSITIVE_INFINITY) {
    return 0;
  }
  let sum = 0n;
  for (const [mantissa, exponent] of products) {
    sum += mantissa << BigInt(exponent - minimum);
  }
  return sum > 0n ? 1 : sum < 0n ? -1 : 0;
}

function exactSide(hyperplane: Hyperplane, point: Point): number {
  const terms: number[][] = hyperplane.normal.map((value, axis) => [value, point[axis]]);
  terms.push([-hyperplane.offset]);
  return exactSignOfSum(terms);
}

function exactOrient(a: Point, b: Point, c: Point): number {
  return exactSignOfSum([
    [b[0], c[1]], [-b[0], a[1]], [-a[0], c[1]],
    [-b[1], c[0]], [b[1], a[0]], [a[1], c[0]],
  ]);
}

function exactInTriangle(point: Point, triangle: readonly Point[]): boolean {
  const [a, b, c] = triangle;
  const orientation = exactOrient(a, b, c);
  const first = exactOrient(a, b, point);
  const second = exactOrient(b, c, point);
  const third = exactOrient(c, a, point);
  return orientation > 0
    ? first >= 0 && second >= 0 && third >= 0
    : first <= 0 && second <= 0 && third <= 0;
}

function exactLocation(hyperplanes: readonly Hyperplane[], point: Point) {
  const result = { above: [] as number[], below: [] as number[], on: [] as number[] };
  hyperplanes.forEach((hyperplane, index) => {
    const sign = exactSide(hyperplane, point);
    (sign > 0 ? result.above : sign < 0 ? result.below : result.on).push(index);
  });
  return result;
}

/** Number of numeric slots reachable from `root` through arrays and plain objects. */
function storedNumbers(root: unknown): number {
  const seen = new Set<unknown>();
  const stack: unknown[] = [root];
  let total = 0;
  while (stack.length > 0) {
    const value = stack.pop();
    if (typeof value === "number") {
      total++;
      continue;
    }
    if (value === null || typeof value !== "object" || seen.has(value)) {
      continue;
    }
    seen.add(value);
    for (const child of Object.values(value as object)) {
      stack.push(child);
    }
  }
  return total;
}

test("BUG: partition tree is exact for small-scale coordinates", () => {
  for (const scale of [1e-6, 1e-12]) {
    const random = seeded(0x37_5ca1e);
    const points: Point[] = [];
    for (let index = 0; index < 150; index++) {
      points.push([random() * 10 * scale, random() * 10 * scale]);
    }
    const tree = buildPartitionTree(points);
    for (let trial = 0; trial < 40; trial++) {
      const triangle: Point[] = [0, 1, 2].map(() => [random() * 10 * scale, random() * 10 * scale]);
      const expected = points.filter((point) => exactInTriangle(point, triangle)).length;
      assert.equal(tree.count(triangle), expected, `scale ${scale}`);
      assert.equal(tree.query(triangle).length, expected, `scale ${scale}`);
    }
  }
});

test("BUG: partition tree prunes covered and separated subtrees", () => {
  const random = seeded(0x37_0b5);
  const points: Point[] = [];
  for (let index = 0; index < 4096; index++) {
    points.push([random(), random()]);
  }
  const tree = buildPartitionTree(points);
  const internals = tree as unknown as { points: Point[] };
  let tests = 0;
  const original = internals.points;
  internals.points = new Proxy(original, {
    get(target, key, receiver) {
      if (typeof key === "string" && /^\d+$/.test(key)) {
        tests++;
      }
      return Reflect.get(target, key, receiver);
    },
  });
  // A triangle covering every point and a thin diagonal sliver with a full bounding box.
  assert.equal(tree.count([[-1, -1], [3, -1], [-1, 3]]), points.length);
  const coveredTests = tests;
  tests = 0;
  const sliver: Point[] = [[0, 0], [1, 1], [1, 1 - 1e-9]];
  const expected = original.filter((point) => exactInTriangle(point, sliver)).length;
  assert.equal(tree.count(sliver), expected);
  const sliverTests = tests;
  internals.points = original;
  assert.ok(coveredTests < points.length / 8, `covered query tested ${coveredTests} points`);
  assert.ok(sliverTests < points.length / 8, `sliver query tested ${sliverTests} points`);
});

test("BUG: arrangement locator uses O(n^2) space", () => {
  const sizes = [64, 128].map((count) => {
    const locator = buildArrangementLocator(randomLines(count, count), { dimensions: 2, rng: 1 });
    return storedNumbers((locator as unknown as { root: unknown }).root);
  });
  assert.ok(sizes[1] / sizes[0] < 5.5, `doubling n multiplied storage by ${sizes[1] / sizes[0]}`);
  assert.ok(sizes[1] < 40 * 128 * 128, `storage ${sizes[1]} for n = 128`);
});

test("BUG: arrangement location is exact at every coordinate scale", () => {
  for (const scale of [1e-6, 1, 1e6]) {
    const random = seeded(0x37_a11);
    const integer = (): number => Math.floor(random() * 7) - 3;
    const lines: Hyperplane[] = [];
    for (let index = 0; index < 24; index++) {
      lines.push(
        index % 2 === 0
          ? { normal: [integer() || 1, integer()], offset: integer() * scale }
          : { normal: [random() * 2 - 1, random() * 2 - 1], offset: (random() * 10 - 5) * scale },
      );
    }
    const locator = buildArrangementLocator(lines, { dimensions: 2, rng: 3 });
    assert.equal(locator.validate(), true);
    const queries: Point[] = [[1e300, 1e300], [-1e300, 5]];
    for (let x = -4; x <= 4; x++) {
      for (let y = -4; y <= 4; y++) {
        queries.push([x * scale, y * scale]);
      }
    }
    for (let sample = 0; sample < 60; sample++) {
      queries.push([(random() * 20 - 10) * scale, (random() * 20 - 10) * scale]);
    }
    for (const point of queries) {
      assert.deepEqual(locator.locate(point), exactLocation(lines, point), `scale ${scale} at ${point}`);
    }
  }
});

test("BUG: cuttings of nearly parallel lines have no overlapping cells", () => {
  for (const seed of [3, 4, 6]) {
    const random = seeded(seed * 13 + 7);
    const lines: Hyperplane[] = [];
    for (let index = 0; index < 20 + seed * 4; index++) {
      lines.push({ normal: [1, 1 + (random() - 0.5) * 1e-9], offset: random() - 0.5 });
    }
    assert.equal(buildCutting(lines, 4, { dimensions: 2, rng: seed }).validate(), true);
    assert.equal(buildArrangementLocator(lines, { dimensions: 2, rng: seed }).validate(), true);
  }
});

test("BUG: three-dimensional cuttings have no overlapping cells", () => {
  for (const seed of [27, 36]) {
    const random = seeded(seed * 31);
    const planes: Hyperplane[] = [];
    for (let index = 0; index < 14; index++) {
      planes.push({
        normal: [random() - 0.5, random() - 0.5, random() - 0.5],
        offset: (random() - 0.5) * 4,
      });
    }
    assert.equal(buildCutting(planes, 2, { dimensions: 3, rng: seed }).validate(), true, `seed ${seed}`);
  }
});

test("BUG: tiny but non-zero hyperplane normals are accepted", () => {
  const lines: Hyperplane[] = [
    { normal: [1e-300, 1e-300], offset: 1e-300 },
    { normal: [1, -1], offset: 0 },
    { normal: [1e300, 0], offset: 0 },
  ];
  const locator = buildArrangementLocator(lines, { dimensions: 2 });
  assert.equal(locator.validate(), true);
  for (const point of [[0.5, 0.5], [1e-301, 0], [0.5, 0.25]] as Point[]) {
    assert.deepEqual(locator.locate(point), exactLocation(lines, point));
  }
  assert.equal(buildCutting(lines, 1, { dimensions: 2 }).validate(), true);
});

// ---------------------------------------------------------------------------------------------
// Deterministic (Chazelle-style) cuttings.

type DeterministicCutting = Cutting & {
  method: string;
  statistics: { signTests: number; refinedCells: number; levels: number };
};

function deterministicCutting(lines: readonly Hyperplane[], r: number, dimensions = 2): DeterministicCutting {
  return buildCutting(lines as Hyperplane[], r, { dimensions, method: "deterministic" }) as DeterministicCutting;
}

function lineFamily(kind: string, count: number, scale: number, seed: number): Hyperplane[] {
  const random = seeded(seed);
  const lines: Hyperplane[] = [];
  for (let index = 0; index < count; index++) {
    switch (kind) {
      case "parallel":
        lines.push({ normal: index % 3 ? [1, 2] : [0, 1], offset: (random() * 20 - 10) * scale });
        break;
      case "vertical":
        lines.push({ normal: index % 2 ? [1, 0] : [random() - 0.5, random() - 0.5], offset: (random() * 20 - 10) * scale });
        break;
      case "concurrent": {
        const a = random() * 2 - 1;
        const b = random() * 2 - 1;
        lines.push({ normal: [a, b], offset: a * (index % 4) * scale + b * (index % 3) * scale });
        break;
      }
      case "coincident": {
        const k = Math.floor(random() * 5);
        lines.push({ normal: [1 + k, 2 - k], offset: k * scale });
        break;
      }
      case "nearlyParallel":
        lines.push({ normal: [1, 1 + (random() - 0.5) * 1e-9], offset: (random() - 0.5) * scale });
        break;
      default:
        lines.push({ normal: [random() * 2 - 1, random() * 2 - 1], offset: (random() * 20 - 10) * scale });
    }
  }
  return lines;
}

test("deterministic cutting is reproducible without a random source", () => {
  const lines = randomLines(300, 0x37_de7);
  const original = Math.random;
  Math.random = () => {
    throw new Error("deterministic construction must not use Math.random");
  };
  let first: DeterministicCutting;
  let second: DeterministicCutting;
  try {
    first = deterministicCutting(lines, 8);
    second = buildCutting(lines, 8, { dimensions: 2, method: "deterministic", rng: 12345 }) as DeterministicCutting;
  } finally {
    Math.random = original;
  }
  assert.equal(first.method, "deterministic");
  assert.deepEqual(first.cells, second.cells, "rng is ignored and output is identical");
  assertCuttingValid(first, lines);
  assert.equal(buildCutting(lines, 8, { dimensions: 2 }).cells.length > 0, true);
  assert.throws(() => buildCutting(lines, 8, { dimensions: 2, method: "bogus" as never }), RangeError);
});

test("deterministic cutting is exact on degenerate line sets at every scale", () => {
  for (const kind of ["random", "parallel", "vertical", "concurrent", "coincident", "nearlyParallel"]) {
    for (const scale of [1e-6, 1, 1e6]) {
      const lines = lineFamily(kind, 48, scale, kind.length * 7 + 1);
      for (const r of [3, 8]) {
        const cutting = deterministicCutting(lines, r);
        assert.equal(cutting.validate(), true, `${kind} at scale ${scale}, r = ${r}`);
        for (const cell of cutting.cells) {
          assert.ok(cell.crossing.length * r <= lines.length);
        }
      }
    }
  }
});

test("deterministic cutting size is O(r^2) and build work is O(n r) (pinned constants)", () => {
  const sizes: number[] = [];
  const work: number[] = [];
  for (const [count, r] of [[400, 4], [400, 8], [400, 16], [800, 8], [1600, 4], [1600, 16]]) {
    const cutting = deterministicCutting(randomLines(count, count + r), r);
    sizes.push(cutting.cells.length / (r * r));
    work.push(cutting.statistics.signTests / (count * r));
  }
  // Measured: cells ≈ 10–14 r², sign tests ≈ 110–135 n r (random lines, n/r ≥ 25).
  assert.ok(Math.max(...sizes) <= 16, `cells / r² = ${sizes.map((x) => x.toFixed(2))}`);
  assert.ok(Math.max(...sizes) / Math.min(...sizes) < 1.5, `cells / r² not flat: ${sizes}`);
  assert.ok(Math.max(...work) <= 170, `sign tests / (n r) = ${work.map((x) => x.toFixed(1))}`);
  assert.ok(Math.max(...work) / Math.min(...work) < 1.5, `build work not flat: ${work}`);
});

test("deterministic cutting validate detects corruption", () => {
  const lines = randomLines(60, 0x37_c0);
  const cutting = deterministicCutting(lines, 4);
  assert.equal(cutting.validate(), true);
  const victim = cutting.cells.find((cell) => cell.crossing.length > 0) as Cell;
  const removed = victim.crossing.pop() as number;
  assert.match(String(cutting.validate()), /crossing/);
  victim.crossing.push(removed);
  victim.crossing.sort((a, b) => a - b);
  victim.below++;
  assert.match(String(cutting.validate()), /below/);
  victim.below--;
  assert.equal(cutting.validate(), true);
  cutting.cells.push(cutting.cells[0]);
  assert.notEqual(cutting.validate(), true);
});

test("deterministic three-dimensional cuttings: valid, reproducible, O(r^3) cells", () => {
  const random = seeded(0x37_3d);
  const planes: Hyperplane[] = [];
  for (let index = 0; index < 16; index++) {
    planes.push({ normal: [random() - 0.5, random() - 0.5, random() - 0.5], offset: (random() - 0.5) * 4 });
  }
  const cutting = deterministicCutting(planes, 2, 3);
  assert.equal(cutting.validate(), true);
  assert.deepEqual(cutting.cells, deterministicCutting(planes, 2, 3).cells);
  for (const cell of cutting.cells) {
    assert.ok(cell.crossing.length * 2 <= planes.length);
  }
  // Size and build work at n = 60 (measured cells/r³ ≈ 400–720, sign tests/(n r²) ≈ 3100–4200).
  const many: Hyperplane[] = [];
  for (let index = 0; index < 60; index++) {
    many.push({ normal: [random() - 0.5, random() - 0.5, random() - 0.5], offset: (random() - 0.5) * 4 });
  }
  for (const r of [2, 3, 4]) {
    const large = deterministicCutting(many, r, 3);
    assert.ok(large.cells.length / r ** 3 <= 900, `r = ${r}: ${large.cells.length / r ** 3} cells / r³`);
    assert.ok(large.statistics.signTests / (60 * r * r) <= 6000, `r = ${r}: build work`);
    for (const cell of large.cells) {
      assert.ok(cell.crossing.length * r <= many.length);
    }
  }
});

// ---------------------------------------------------------------------------------------------
// Multilevel cutting tree (polylogarithmic simplex range searching).

function pointFamily(kind: string, count: number, scale: number, seed: number, dimensions = 2): Point[] {
  const random = seeded(seed);
  const points: Point[] = [];
  for (let index = 0; index < count; index++) {
    if (kind === "grid") {
      points.push(Array.from({ length: dimensions }, () => (Math.floor(random() * 7) - 3) * scale));
    } else if (kind === "collinear") {
      const t = Math.floor(random() * 9) - 4;
      points.push(Array.from({ length: dimensions }, (_, axis) => (t * (axis + 1) + (index % 3 === 0 ? axis : 0)) * scale));
    } else if (kind === "duplicates" && index % 4 === 0 && points.length > 0) {
      points.push([...points[Math.floor(random() * points.length)]]);
    } else {
      points.push(Array.from({ length: dimensions }, () => (random() * 10 - 5) * scale));
    }
  }
  return points;
}

function randomQuery(random: () => number, points: readonly Point[], scale: number, vertices: number, dimensions = 2): Point[] {
  return Array.from({ length: vertices }, () =>
    random() < 0.4
      ? [...points[Math.floor(random() * points.length)]]
      : Array.from({ length: dimensions }, () => (Math.floor(random() * 9) - 4) * scale * (random() < 0.5 ? 1 : 1.37)));
}

test("cutting tree matches the linear-space partition tree and brute force (2D, all scales)", () => {
  for (const scale of [1e-6, 1, 1e6]) {
    for (const kind of ["random", "grid", "collinear", "duplicates"]) {
      const points = pointFamily(kind, 32, scale, kind.length * 31 + 5);
      const tree = buildCuttingPartitionTree(points);
      const reference = buildPartitionTree(points, points.map((_, index) => index));
      if (scale !== 1) {
        assert.equal(tree.validate(), true, `${kind} at ${scale}`);
      }
      const random = seeded(kind.length + 99);
      for (let trial = 0; trial < 60; trial++) {
        const vertices = [1, 2, 3, 3, 3, 4][trial % 6];
        const simplex = randomQuery(random, points, scale, vertices);
        const expected = reference.query(simplex);
        const reported = tree.query(simplex).map((point) => points.indexOf(point as Point));
        assert.equal(tree.count(simplex), expected.length, `${kind} at ${scale}: ${JSON.stringify(simplex)}`);
        assert.deepEqual(reported, expected, "reported in insertion order");
        if (vertices === 3 && exactOrient(simplex[0], simplex[1], simplex[2]) !== 0) {
          const brute = points.filter((point) => exactInTriangle(point, simplex)).length;
          assert.equal(expected.length, brute);
        }
      }
    }
  }
});

test("cutting tree carries values, entries, and supports three dimensions", () => {
  const points: Point[] = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5], [0.5, 0.5]];
  const values = ["a", "b", "c", "d", "e", "f"];
  const tree = new CuttingPartitionTree(points, values, { leafSize: 1 });
  assert.equal(tree.size, 6);
  assert.deepEqual(tree.query([[0, 0], [1, 0], [0, 1]]), ["a", "b", "c", "e", "f"]);
  assert.deepEqual(tree.query([[0.5, 0.5]]), ["e", "f"]);
  assert.deepEqual(tree.query([[0, 0], [1, 1]]), ["a", "d", "e", "f"]);
  const entries = buildCuttingPartitionTree(points.map((point, index) => ({ point, value: index * 10 })));
  assert.deepEqual(entries.query([[1, 1], [1, 0], [0, 1]]), [10, 20, 30, 40, 50]);
  assert.equal(entries.validate(), true);
  assert.equal(buildCuttingPartitionTree([] as Point[]).count([[0, 0], [1, 0], [0, 1]]), 0);
  assert.throws(() => tree.count([]), RangeError);
  assert.throws(() => buildCuttingPartitionTree(points, { leafSize: 0 }), RangeError);

  for (const scale of [1e-6, 1, 1e6]) {
    for (const kind of ["random", "grid"]) {
      const cloud = pointFamily(kind, 20, scale, kind.length + 3, 3);
      const spatial = buildCuttingPartitionTree(cloud, { dimensions: 3 });
      const reference = buildPartitionTree(cloud, cloud.map((_, index) => index), { dimensions: 3 });
      assert.equal(spatial.validate(), true);
      const random = seeded(scale === 1 ? 5 : 6);
      for (let trial = 0; trial < 40; trial++) {
        const simplex = randomQuery(random, cloud, scale, trial % 8 === 0 ? 3 : 4, 3);
        assert.equal(spatial.count(simplex), reference.count(simplex), `${kind} 3D at ${scale}`);
        assert.equal(spatial.query(simplex).length, reference.count(simplex));
      }
    }
  }
});

test("cutting tree is deterministic and validate detects corruption", () => {
  const points = pointFamily("random", 40, 1, 0x37_77);
  const tree = buildCuttingPartitionTree(points);
  assert.deepEqual(tree.storage(), buildCuttingPartitionTree(points).storage());
  assert.equal(tree.validate(), true);
  type Face = { canonical: { indices: Int32Array; next: unknown }; child: unknown };
  const root = (tree as unknown as { root: { orthants: Face[]; size: number } }).root;
  const face = root.orthants.find((candidate) => candidate.canonical.indices.length > 1) as Face;
  const original = face.canonical.indices;
  face.canonical.indices = original.slice(1);
  assert.match(String(tree.validate()), /canonical/);
  face.canonical.indices = original;
  root.size++;
  assert.match(String(tree.validate()), /size/);
  root.size--;
  const withChild = root.orthants.find((candidate) => candidate.child !== undefined) as Face;
  const child = withChild.child;
  withChild.child = undefined;
  assert.match(String(tree.validate()), /subtree/);
  withChild.child = child;
  assert.equal(tree.validate(), true);
});

test("cutting tree query cost is O(log^3 n) and space is O(n^2 polylog n) (measured)", () => {
  const ratios: number[] = [];
  const levelZero: number[] = [];
  let lastStorage = 0;
  for (const count of [16, 32, 64]) {
    const random = seeded(count);
    const points: Point[] = Array.from({ length: count }, () => [random() * 2 - 1, random() * 2 - 1]);
    const tree = buildCuttingPartitionTree(points);
    const reference = buildPartitionTree(points);
    let work = 0;
    const queries = 120;
    for (let trial = 0; trial < queries; trial++) {
      // Large triangles whose boundary crosses the whole set.
      const simplex: Point[] = [[random() * 4 - 3, -1.5], [random() * 4 - 1, -1.5], [random() * 2 - 1, 3]];
      assert.equal(tree.count(simplex), reference.count(simplex));
      work += tree.lastQueryStatistics.nodes + tree.lastQueryStatistics.pointTests;
    }
    ratios.push(work / queries / Math.log2(count) ** 3);
    const storage = tree.storage();
    levelZero.push(storage.byLevel[0].storedIndices / (count * count));
    const total = storage.storedIndices / (count * count * Math.log2(count) ** 2);
    assert.ok(total < 8, `n = ${count}: stored / (n² log² n) = ${total}`);
    lastStorage = total;
  }
  // Measured: (nodes + point tests) / log³ n ≈ 0.27, 0.26, 0.24 (0.21 at 128, 0.19 at 256).
  assert.ok(Math.max(...ratios) < 0.4, `query work / log³ n = ${ratios}`);
  assert.ok(Math.max(...ratios) / Math.min(...ratios) < 1.5, `query work not flat: ${ratios}`);
  // One cutting-tree level stores ≈ 1.8 n² indices (flat); the full structure ≈ 2.5 n² log² n at 64.
  assert.ok(levelZero[2] / levelZero[1] < 1.3 && levelZero[2] < 2.5, `level 0 / n² = ${levelZero}`);
  assert.ok(lastStorage > 0);
});
