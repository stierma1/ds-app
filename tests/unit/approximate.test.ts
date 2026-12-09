import test from "node:test";
import assert from "node:assert/strict";

import {
  AnnulusIndex,
  ApproximateKdTree,
  BBDTree,
  EpsilonKernel,
  euclideanDistance,
  expandBounds,
} from "../../src/index.ts";
import type {
  ApproximateOptions,
  ApproximateSpatialIndex,
  Bounds,
  Point,
} from "../../src/index.ts";

const EPSILON = 1e-9;

interface ApproxVariant {
  readonly name: string;
  readonly type: string;
  create(
    dimensions?: number,
    epsilon?: number,
    options?: Partial<ApproximateOptions>,
  ): ApproximateSpatialIndex<string>;
  deserialize(
    json: unknown,
    options?: Partial<ApproximateOptions>,
  ): ApproximateSpatialIndex<string>;
}

const variants: ApproxVariant[] = [
  {
    name: "BBDTree",
    type: "BBDTree",
    create: (dimensions = 2, epsilon = 0.1, options = {}) =>
      new BBDTree<string>({ dimensions, epsilon, ...options }),
    deserialize: (json, options) => BBDTree.deserialize<string>(json, options),
  },
  {
    name: "AnnulusIndex",
    type: "AnnulusIndex",
    create: (dimensions = 2, epsilon = 0.1, options = {}) =>
      new AnnulusIndex<string>({ dimensions, epsilon, ...options }),
    deserialize: (json, options) =>
      AnnulusIndex.deserialize<string>(json, options),
  },
  {
    name: "ApproximateKdTree",
    type: "ApproximateKdTree",
    create: (dimensions = 2, epsilon = 0.1, options = {}) =>
      new ApproximateKdTree<string>({ dimensions, epsilon, ...options }),
    deserialize: (json, options) =>
      ApproximateKdTree.deserialize<string>(json, options),
  },
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomPoint(random: () => number, dimensions: number): number[] {
  const point = new Array<number>(dimensions);
  for (let index = 0; index < dimensions; index++) {
    point[index] = random() * 100;
  }
  return point;
}

function inBox(point: Point, bounds: Bounds): boolean {
  for (let axis = 0; axis < point.length; axis++) {
    if (
      (point[axis] as number) < (bounds.min[axis] as number) ||
      (point[axis] as number) > (bounds.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function bruteNearest(
  points: readonly Point[],
  values: readonly string[],
  query: Point,
  k: number,
  metric: (a: Point, b: Point) => number = euclideanDistance,
): Array<{ value: string; distance: number }> {
  return points
    .map((point, index) => ({
      value: values[index] as string,
      distance: metric(query, point),
      index,
    }))
    .sort((a, b) => a.distance - b.distance || a.index - b.index)
    .slice(0, k)
    .map(({ value, distance }) => ({ value, distance }));
}

function bruteAnnulus(
  points: readonly Point[],
  values: readonly string[],
  center: Point,
  inner: number,
  outer: number,
): string[] {
  const found: Array<{ value: string; index: number }> = [];
  points.forEach((point, index) => {
    const distance = euclideanDistance(center, point);
    if (distance >= inner && distance <= outer) {
      found.push({ value: values[index] as string, index });
    }
  });
  found.sort((a, b) => a.index - b.index);
  return found.map((entry) => entry.value);
}

function assertClose(actual: number, expected: number, label: string): void {
  assert.ok(
    Math.abs(actual - expected) <= EPSILON + 1e-9 * Math.abs(expected),
    `${label}: ${actual} != ${expected}`,
  );
}

test("approximate point indexes share the contract", () => {
  for (const variant of variants) {
    const index = variant.create();
    assert.equal(index.size, 0, `${variant.name}: empty size`);
    assert.equal(index.isEmpty(), true, `${variant.name}: empty`);
    assert.deepEqual(index.toArray(), [], `${variant.name}: empty array`);
    assert.deepEqual(
      [...index],
      [],
      `${variant.name}: empty iterator`,
    );
    assert.equal(index.nearest([0, 0]), undefined, `${variant.name}: empty nn`);
    assert.deepEqual(
      index.nearestK([0, 0], 3),
      [],
      `${variant.name}: empty knn`,
    );
    assert.deepEqual(
      index.search({ min: [0, 0], max: [1, 1] }),
      [],
      `${variant.name}: empty search`,
    );
    assert.deepEqual(index.annulus([0, 0], 0, 1), [], `${variant.name}: empty annulus`);
    assert.equal(index.validate(), true, `${variant.name}: empty validate`);

    const points: Point[] = [
      [1, 2],
      [4, 5],
      [2, 8],
      [7, 1],
      [3, 3],
      [1, 2],
    ];
    const values = points.map((_, position) => `v${position}`);
    points.forEach((point, position) => {
      index.insert(point, values[position] as string);
    });
    assert.equal(index.size, points.length, `${variant.name}: size`);
    assert.deepEqual(index.toArray(), values, `${variant.name}: insertion order`);
    assert.deepEqual([...index], values, `${variant.name}: iterator`);

    const boxes: Bounds[] = [
      { min: [0, 0], max: [5, 5] },
      { min: [2, 1], max: [7, 6] },
      { min: [9, 9], max: [10, 10] },
    ];
    for (const box of boxes) {
      assert.deepEqual(
        index.search(box, 0),
        points
          .map((point, position) => ({ point, value: values[position] }))
          .filter((entry) => inBox(entry.point, box))
          .map((entry) => entry.value),
        `${variant.name}: exact search ${JSON.stringify(box)}`,
      );
    }

    const queries: Point[] = [
      [0, 0],
      [3, 3],
      [5, 5],
    ];
    for (const query of queries) {
      for (const k of [1, 3, 100]) {
        const expected = bruteNearest(points, values, query, k);
        const actual = index.nearestK(query, k, 0);
        assert.equal(actual.length, expected.length, `${variant.name}: knn length`);
        actual.forEach((result, position) => {
          assert.equal(result.value, (expected[position] as { value: string }).value);
          assertClose(
            result.distance,
            (expected[position] as { distance: number }).distance,
            `${variant.name}: knn distance`,
          );
          assert.equal(result.errorBound, 1);
        });
      }
      const nearest = index.nearest(query, 0);
      const expected = bruteNearest(points, values, query, 1)[0];
      assert.equal(nearest?.value, expected?.value, `${variant.name}: nearest`);
      assertClose(nearest?.distance ?? Number.NaN, expected?.distance ?? Number.NaN, `${variant.name}: nearest distance`);
      assert.equal(nearest?.errorBound, 1);
    }

    for (const [inner, outer] of [
      [0, 3],
      [1, 4],
      [2.5, 6],
      [20, 30],
    ] as Array<[number, number]>) {
      assert.deepEqual(
        index.annulus([3, 3], inner, outer),
        bruteAnnulus(points, values, [3, 3], inner, outer),
        `${variant.name}: annulus ${inner}..${outer}`,
      );
    }
    assert.equal(index.validate(), true, `${variant.name}: validate after queries`);

    assert.equal(index.delete([1, 2], "v5"), true, `${variant.name}: delete value`);
    assert.equal(index.size, points.length - 1);
    assert.equal(index.delete([9, 9]), false);
    assert.equal(index.delete([7, 1]), true);
    assert.deepEqual(
      index.toArray(),
      ["v0", "v1", "v2", "v4"],
      `${variant.name}: after deletes`,
    );
    assert.equal(index.validate(), true, `${variant.name}: validate after deletes`);

    index.clear();
    assert.equal(index.size, 0);
    assert.deepEqual(index.toArray(), []);
    assert.equal(index.validate(), true);

    index.build([
      [[0, 0], "a"],
      [[1, 1], "b"],
    ]);
    assert.deepEqual(index.toArray(), ["a", "b"], `${variant.name}: build`);
    assert.equal(index.validate(), true);
  }
});

test("approximate nearest results respect the 1 + epsilon ratio", () => {
  const random = seeded(0xa11ce);
  for (const variant of variants) {
    const dimensions = 2;
    const points: Point[] = [];
    const values: string[] = [];
    for (let index = 0; index < 160; index++) {
      points.push(randomPoint(random, dimensions));
      values.push(`p${index}`);
    }
    const queries: Point[] = Array.from({ length: 40 }, () =>
      randomPoint(random, dimensions),
    );
    for (const epsilon of [0.05, 0.2, 0.75]) {
      const index = variant.create(dimensions, epsilon);
      index.build(points.map((point, position) => [point, values[position] as string]));
      assert.equal(index.validate(), true);
      for (const query of queries) {
        const exact = bruteNearest(points, values, query, 1)[0] as {
          value: string;
          distance: number;
        };
        const result = index.nearest(query);
        assert.ok(result !== undefined);
        assert.ok(Number.isFinite(result.distance), "finite distance");
        assert.ok(
          result.distance >= exact.distance - EPSILON,
          `${variant.name}: reported distance below exact nearest`,
        );
        assert.ok(
          result.distance <= (1 + epsilon) * exact.distance + EPSILON,
          `${variant.name}: distance ratio ${result.distance / exact.distance} > ${1 + epsilon}`,
        );
        const ratio = exact.distance === 0 ? 0 : result.distance / exact.distance;
        assert.ok(
          result.errorBound >= ratio - EPSILON,
          `${variant.name}: errorBound ${result.errorBound} below realized ratio ${ratio}`,
        );
        assert.ok(
          result.errorBound <= 1 + epsilon + EPSILON,
          `${variant.name}: errorBound ${result.errorBound} exceeds ${1 + epsilon}`,
        );

        const k = 5;
        const exactK = bruteNearest(points, values, query, k);
        const actualK = index.nearestK(query, k);
        assert.equal(actualK.length, k, `${variant.name}: k results`);
        actualK.forEach((candidate, position) => {
          const truth = exactK[position] as { value: string; distance: number };
          assert.ok(
            candidate.distance <= (1 + epsilon) * truth.distance + EPSILON,
            `${variant.name}: kth ${position} ratio ${candidate.distance / truth.distance}`,
          );
          assert.ok(
            candidate.errorBound <= 1 + epsilon + EPSILON,
            `${variant.name}: kth errorBound`,
          );
          const ratio =
            truth.distance === 0
              ? 0
              : candidate.distance / truth.distance;
          assert.ok(
            candidate.errorBound >= ratio - EPSILON,
            `${variant.name}: kth errorBound ${candidate.errorBound} below realized ratio ${ratio}`,
          );
        });
      }
    }
  }
});

test("approximate search never omits an exact-inside point", () => {
  const random = seeded(0x5ea2c4);
  for (const variant of variants) {
    const points: Point[] = [];
    const values: string[] = [];
    for (let index = 0; index < 120; index++) {
      points.push(randomPoint(random, 2));
      values.push(`p${index}`);
    }
    for (const epsilon of [0.1, 0.4]) {
      const index = variant.create(2, epsilon);
      index.build(points.map((point, position) => [point, values[position] as string]));
      for (let query = 0; query < 20; query++) {
        const corner = randomPoint(random, 2).map((coordinate) =>
          coordinate - 20,
        ) as unknown as Point;
        const bounds: Bounds = {
          min: corner,
          max: corner.map((coordinate) => (coordinate as number) + 40) as unknown as Point,
        };
        const widened = expandBounds(bounds, epsilon, 2);
        const result = index.search(bounds, epsilon);
        const resultSet = new Set(result);
        for (let position = 0; position < points.length; position++) {
          if (inBox(points[position] as Point, bounds)) {
            assert.ok(
              resultSet.has(values[position] as string),
              `${variant.name}: omitted exact-inside point`,
            );
          }
          if (resultSet.has(values[position] as string)) {
            assert.ok(
              inBox(points[position] as Point, widened),
              `${variant.name}: reported point outside the widened box`,
            );
          }
        }
      }
    }
  }
});

test("approximate queries are deterministic", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.25);
    for (let value = 0; value < 60; value++) {
      index.insert([(value * 37) % 101, (value * 53) % 97], `v${value}`);
    }
    const first = index.nearest([30, 30]);
    const second = index.nearest([30, 30]);
    assert.deepEqual(first, second, `${variant.name}: deterministic nearest`);
    assert.deepEqual(
      index.nearestK([30, 30], 6),
      index.nearestK([30, 30], 6),
      `${variant.name}: deterministic knn`,
    );
    assert.deepEqual(
      index.search({ min: [10, 10], max: [60, 60] }, 0.3),
      index.search({ min: [10, 10], max: [60, 60] }, 0.3),
      `${variant.name}: deterministic search`,
    );
  }
});

test("degenerate inputs preserve exact semantics", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.5);
    index.build([
      [[1, 1], "a"],
      [[1, 1], "b"],
      [[1, 1], "c"],
    ]);
    assert.equal(index.size, 3);
    assert.deepEqual(
      index.nearestK([1, 1], 3, 0).map((result) => result.value),
      ["a", "b", "c"],
      `${variant.name}: duplicate tie order`,
    );
    assert.equal(index.nearest([1, 1], 0)?.distance, 0);
    assert.deepEqual(
      index.search({ min: [1, 1], max: [1, 1] }, 0),
      ["a", "b", "c"],
      `${variant.name}: duplicate search`,
    );
    assert.deepEqual(
      index.annulus([1, 1], 0, 0),
      ["a", "b", "c"],
      `${variant.name}: duplicate annulus`,
    );
    assert.equal(index.validate(), true);

    const line = variant.create(2, 0.3);
    const linePoints: Point[] = [
      [0, 0],
      [1, 1],
      [2, 2],
      [3, 3],
      [4, 4],
    ];
    line.build(linePoints.map((point, position) => [point, `l${position}`]));
    assert.deepEqual(
      line.nearestK([2.1, 2.1], 5, 0).map((result) => result.value),
      ["l2", "l3", "l1", "l4", "l0"],
      `${variant.name}: collinear exact order`,
    );
    assert.equal(line.validate(), true);
  }
});

test("epsilon, k, and annulus arguments are validated", () => {
  for (const variant of variants) {
    assert.throws(() => variant.create(2, -0.1), RangeError);
    assert.throws(() => variant.create(2, Number.NaN), TypeError);
    assert.throws(
      () => new BBDTree<string>({ dimensions: 2 } as unknown as ApproximateOptions),
      TypeError,
    );
    const index = variant.create();
    index.insert([0, 0], "a");
    assert.throws(() => index.nearest([0, 0], -1), RangeError);
    assert.throws(() => index.nearest([0, 0], Number.POSITIVE_INFINITY), TypeError);
    assert.throws(() => index.nearestK([0, 0], 1.5), TypeError);
    assert.throws(() => index.nearestK([0, 0], -1), RangeError);
    assert.throws(() => index.annulus([0, 0], -1, 2), RangeError);
    assert.throws(() => index.annulus([0, 0], 2, 1), RangeError);
    assert.throws(() => index.annulus([0, 0], Number.NaN, 1), TypeError);
    assert.throws(() => index.insert([0, 0], undefined as unknown as string), TypeError);
    assert.throws(() => index.insert([0], "bad"), RangeError);
    assert.deepEqual(index.nearestK([0, 0], 0), []);
    assert.equal(index.validate(), true);
  }
});

test("exact mode can be selected per query", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.75);
    index.build([
      [[0, 0], "a"],
      [[10, 0], "b"],
      [[4, 0], "c"],
    ]);
    const approximate = index.nearest([3.9, 0]);
    assert.ok(approximate !== undefined);
    const exact = index.nearest([3.9, 0], 0);
    assert.equal(exact?.value, "c");
    assert.equal(exact?.errorBound, 1);
    assert.deepEqual(
      index.nearestK([3.9, 0], 2, 0).map((result) => result.value),
      ["c", "a"],
    );
  }
});

test("serialization round-trips every approximate index", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.2, { leafSize: 4 });
    index.build([
      [[0, 0], "a"],
      [[5, 0], "b"],
      [[0, 5], "c"],
      [[5, 5], "d"],
    ]);
    const json = index.serialize();
    const record = JSON.parse(json) as {
      type?: unknown;
      epsilon?: unknown;
      dimensions?: unknown;
      leafSize?: unknown;
    };
    assert.equal(record.type, variant.type);
    assert.equal(record.epsilon, 0.2);
    assert.equal(record.dimensions, 2);
    assert.equal(record.leafSize, 4);

    const restored = variant.deserialize(json);
    assert.equal(restored.epsilon, 0.2);
    assert.equal(restored.dimensions, 2);
    assert.deepEqual(restored.toArray(), index.toArray());
    assert.deepEqual(restored.nearest([5, 5], 0), index.nearest([5, 5], 0));
    assert.equal(restored.validate(), true);

    assert.throws(() => variant.deserialize(json, { dimensions: 3 }), TypeError);
    assert.throws(() => variant.deserialize(json, { epsilon: 0.3 }), TypeError);
    assert.throws(() => variant.deserialize(json, { leafSize: 8 }), TypeError);
    assert.throws(() => variant.deserialize("{}"), TypeError);
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({ type: variant.type, version: 1, dimensions: 2 }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            dimensions: 2,
            epsilon: -1,
            entries: [],
          }),
        ),
      // Malformed payloads report TypeError (common contract, Serialization).
      TypeError,
    );
  }
});

test("custom metrics force exact approximate-index queries", () => {
  const manhattan = (a: Point, b: Point): number => {
    let sum = 0;
    for (let axis = 0; axis < a.length; axis++) {
      sum += Math.abs((a[axis] as number) - (b[axis] as number));
    }
    return sum;
  };
  for (const variant of variants) {
    const points: Point[] = [
      [0, 0],
      [2, 2],
      [4, 0],
      [1, 5],
    ];
    const values = ["a", "b", "c", "d"];
    const index = variant.create(2, 0.5, { metric: manhattan });
    index.build(points.map((point, position) => [point, values[position] as string]));
    for (const query of [[1, 1], [3, 2], [0, 4]] as Point[]) {
      const expected = bruteNearest(points, values, query, 2, manhattan);
      const actual = index.nearestK(query, 2, 0.2);
      assert.deepEqual(
        actual.map((result) => ({ value: result.value, distance: result.distance })),
        expected,
        `${variant.name}: custom-metric exact knn`,
      );
      assert.equal(actual[0]?.errorBound, 1);
    }
    const restored = variant.deserialize(index.serialize(), {
      metric: manhattan,
    });
    assert.deepEqual(
      restored.nearestK([1, 1], 2, 0),
      index.nearestK([1, 1], 2, 0),
    );
    assert.equal(restored.validate(), true);
  }
});

test("validate detects corrupted approximate indexes", () => {
  const bbd = new BBDTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 2 });
  bbd.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
    [[4, 4], "e"],
  ]);
  assert.equal(bbd.validate(), true);
  const bbdRoot = (bbd as unknown as {
    _root: {
      outer: Bounds;
      inner: { min: number[]; max: number[] };
      left: { outer: Bounds } | null;
    } | null;
  })._root;
  assert.ok(bbdRoot !== null);
  if (bbdRoot !== null) {
    bbdRoot.inner.min[0] = (bbdRoot.outer.max[0] as number) + 1;
    assert.equal(typeof bbd.validate(), "string");
  }

  const bbd2 = new BBDTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 2 });
  bbd2.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
    [[4, 4], "e"],
  ]);
  const bbd2Root = (bbd2 as unknown as {
    _root: { left: { outer: { min: number[] } } | null } | null;
  })._root;
  if (bbd2Root?.left !== null && bbd2Root?.left !== undefined) {
    bbd2Root.left.outer.min[0] = 100;
    assert.equal(typeof bbd2.validate(), "string");
  }

  const bbd3 = new BBDTree<string>({ dimensions: 2, epsilon: 0.1 });
  bbd3.insert([0, 0], "a");
  (bbd3 as unknown as { epsilon: number }).epsilon = -1;
  assert.equal(typeof bbd3.validate(), "string");

  const kd = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1 });
  kd.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
  ]);
  assert.equal(kd.validate(), true);
  const kdRoot = (kd as unknown as {
    _root: { min: number[] } | null;
  })._root;
  if (kdRoot !== null) {
    kdRoot.min[0] = 100;
    assert.equal(typeof kd.validate(), "string");
  }

  const kd2 = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1 });
  kd2.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
  ]);
  const kd2Root = (kd2 as unknown as {
    _root: { entries: Array<{ point: number[] }> | null } | null;
  })._root;
  assert.ok(kd2Root?.entries != null);
  if (kd2Root?.entries != null) {
    (kd2Root.entries[0] as { point: number[] }).point[0] = 99;
    assert.equal(typeof kd2.validate(), "string");
  }
});

test("an invalid build leaves the previous contents intact", () => {
  for (const variant of variants) {
    const index = variant.create();
    index.insert([0, 0], "a");
    assert.throws(
      () =>
        index.build([
          [[1, 1], "b"],
          [[2], "bad"] as unknown as [Point, string],
        ]),
      RangeError,
    );
    assert.deepEqual(index.toArray(), ["a"]);
    assert.equal(index.size, 1);
    assert.equal(index.validate(), true);
  }
});

/* ---- EpsilonKernel ---- */

function trueWidth(points: readonly Point[], direction: Point): number {
  let norm = 0;
  for (const coordinate of direction) {
    norm += coordinate * coordinate;
  }
  norm = Math.sqrt(norm);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    let projection = 0;
    for (let axis = 0; axis < direction.length; axis++) {
      projection +=
        ((point[axis] as number) * (direction[axis] as number)) / norm;
    }
    if (projection < min) {
      min = projection;
    }
    if (projection > max) {
      max = projection;
    }
  }
  return max - min;
}

function bruteMeb2D(points: readonly Point[]): { center: number[]; radius: number } {
  let best = { center: [...(points[0] as Point)], radius: Number.POSITIVE_INFINITY };
  const covers = (center: readonly number[], radius: number): boolean =>
    points.every(
      (point) =>
        euclideanDistance(center as unknown as Point, point) <= radius + 1e-7,
    );

  for (let a = 0; a < points.length; a++) {
    for (let b = a + 1; b < points.length; b++) {
      const pa = points[a] as Point;
      const pb = points[b] as Point;
      const center = [
        ((pa[0] as number) + (pb[0] as number)) / 2,
        ((pa[1] as number) + (pb[1] as number)) / 2,
      ];
      const radius = euclideanDistance(center as unknown as Point, pa);
      if (radius < best.radius && covers(center, radius)) {
        best = { center, radius };
      }
    }
  }

  for (let a = 0; a < points.length; a++) {
    for (let b = a + 1; b < points.length; b++) {
      for (let c = b + 1; c < points.length; c++) {
        const pa = points[a] as Point;
        const pb = points[b] as Point;
        const pc = points[c] as Point;
        const ax = pa[0] as number;
        const ay = pa[1] as number;
        const bx = pb[0] as number;
        const by = pb[1] as number;
        const cx = pc[0] as number;
        const cy = pc[1] as number;
        const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
        if (Math.abs(d) < 1e-12) {
          continue;
        }
        const center = [
          ((ax * ax + ay * ay) * (by - cy) +
            (bx * bx + by * by) * (cy - ay) +
            (cx * cx + cy * cy) * (ay - by)) /
            d,
          ((ax * ax + ay * ay) * (cx - bx) +
            (bx * bx + by * by) * (ax - cx) +
            (cx * cx + cy * cy) * (bx - ax)) /
            d,
        ];
        const radius = euclideanDistance(center as unknown as Point, pa);
        if (radius < best.radius && covers(center, radius)) {
          best = { center, radius };
        }
      }
    }
  }
  return best;
}

test("epsilon kernel preserves width and extent in two dimensions", () => {
  const random = seeded(0x1234);
  const points: Point[] = [];
  for (let index = 0; index < 400; index++) {
    points.push(randomPoint(random, 2));
  }
  // Add predictable extreme points so the bounding box is non-random.
  points.push([-10, -10], [110, -10], [-10, 110], [110, 110]);

  const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  kernel.build(points);
  assert.equal(kernel.dimensions, 2);
  assert.equal(kernel.epsilon, 0.1);
  assert.equal(kernel.validate(), true);
  assert.ok(kernel.size > 0);
  assert.ok(kernel.size < points.length, "hull should drop interior points");

  const directions: Point[] = [
    [1, 0],
    [0, 1],
    [1, 1],
    [1, -1],
    [2, 3],
    [-1, 4],
    [0.3, -0.7],
  ];
  for (const direction of directions) {
    const expected = trueWidth(points, direction);
    const actual = kernel.width(direction);
    assertClose(actual, expected, `width ${JSON.stringify(direction)}`);
    assert.ok(
      actual >= expected / (1 + kernel.epsilon) - EPSILON,
      "width is within the approximate bound",
    );
  }

  const extent = kernel.extent();
  assert.ok(extent !== undefined);
  if (extent !== undefined) {
    assert.deepEqual(extent.min, [-10, -10]);
    assert.deepEqual(extent.max, [110, 110]);
  }

  let trueDiameter = 0;
  for (let a = 0; a < points.length; a++) {
    for (let b = a + 1; b < points.length; b++) {
      const distance = euclideanDistance(
        points[a] as Point,
        points[b] as Point,
      );
      if (distance > trueDiameter) {
        trueDiameter = distance;
      }
    }
  }
  assertClose(kernel.diameter(), trueDiameter, "diameter");

  assert.equal(kernel.validate(), true);
});

test("epsilon kernel handles degenerate and collinear sets", () => {
  const empty = new EpsilonKernel({ dimensions: 2, epsilon: 0.2 });
  empty.build([]);
  assert.equal(empty.size, 0);
  assert.equal(empty.isEmpty(), true);
  assert.equal(empty.extent(), undefined);
  assert.equal(empty.diameter(), 0);
  assert.equal(empty.width([1, 0]), 0);
  assert.equal(empty.minimumEnclosingBall(), undefined);
  assert.equal(empty.validate(), true);

  const duplicates = new EpsilonKernel({ dimensions: 2, epsilon: 0.2 });
  duplicates.build([
    [1, 1],
    [1, 1],
    [1, 1],
  ]);
  assert.equal(duplicates.size, 1);
  assert.deepEqual(duplicates.toArray(), [[1, 1]]);
  assert.equal(duplicates.diameter(), 0);
  assert.equal(duplicates.minimumEnclosingBall()?.radius, 0);

  const collinear = new EpsilonKernel({ dimensions: 2, epsilon: 0.2 });
  const line: Point[] = [];
  for (let index = 0; index <= 300; index++) {
    line.push([index, 2 * index]);
  }
  collinear.build(line);
  assert.equal(collinear.size, 2);
  assertClose(collinear.width([1, 2]), trueWidth(line, [1, 2]), "line width");
  assertClose(collinear.width([-2, 1]), 0, "perpendicular width");
  assert.equal(collinear.validate(), true);
});

test("epsilon kernel retains small higher-dimensional sets exactly", () => {
  const random = seeded(0x77);
  const points: Point[] = [];
  for (let index = 0; index < 120; index++) {
    points.push(randomPoint(random, 3));
  }
  const kernel = new EpsilonKernel({ dimensions: 3, epsilon: 0.25 });
  kernel.build(points);
  assert.equal(kernel.size, points.length, "small 3-D set is exact");
  for (const direction of [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 2, 3],
    [-3, 1, 2],
  ] as Point[]) {
    assertClose(
      kernel.width(direction),
      trueWidth(points, direction),
      `3-D width ${JSON.stringify(direction)}`,
    );
  }
  assert.equal(kernel.validate(), true);
});

test("epsilon kernel large higher-dimensional sets keep an exact extent", () => {
  const random = seeded(0x99);
  const points: Point[] = [];
  for (let index = 0; index < 700; index++) {
    points.push(randomPoint(random, 3));
  }
  const kernel = new EpsilonKernel({ dimensions: 3, epsilon: 0.2 });
  kernel.build(points);
  assert.equal(kernel.validate(), true);
  assert.ok(kernel.size < points.length, "large 3-D set is reduced");
  const extent = kernel.extent();
  const expectedMin = [Infinity, Infinity, Infinity];
  const expectedMax = [-Infinity, -Infinity, -Infinity];
  for (const point of points) {
    for (let axis = 0; axis < 3; axis++) {
      expectedMin[axis] = Math.min(
        expectedMin[axis] as number,
        point[axis] as number,
      );
      expectedMax[axis] = Math.max(
        expectedMax[axis] as number,
        point[axis] as number,
      );
    }
  }
  assert.ok(extent !== undefined);
  if (extent !== undefined) {
    assert.deepEqual(extent.min, expectedMin);
    assert.deepEqual(extent.max, expectedMax);
  }
});

test("epsilon kernel approximates the minimum enclosing ball", () => {
  const points: Point[] = [
    [0, 0],
    [4, 0],
    [0, 3],
    [4, 3],
    [2, 1.5],
    [1, 1],
  ];
  const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.05 });
  kernel.build(points);
  assert.equal(kernel.size, 4, "rectangle hull has four vertices");
  const exact = bruteMeb2D(points);
  const ball = kernel.minimumEnclosingBall();
  assert.ok(ball !== undefined);
  if (ball !== undefined) {
    assert.equal(ball.center.length, 2);
    assert.ok(ball.radius >= exact.radius - 1e-5);
    assert.ok(
      ball.radius <= (1 + kernel.epsilon) * exact.radius + 1e-5,
      `meb radius ${ball.radius} vs ${exact.radius}`,
    );
    for (const point of points) {
      assert.ok(
        euclideanDistance(ball.center, point) <= ball.radius + 1e-5,
        "ball contains every point",
      );
    }
  }
});

test("epsilon kernel validates, serializes, and copies defensively", () => {
  const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  kernel.build([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
    [0.5, 0.5],
  ]);
  assert.equal(kernel.validate(), true);

  const json = kernel.serialize();
  const record = JSON.parse(json) as {
    type?: unknown;
    epsilon?: unknown;
    dimensions?: unknown;
  };
  assert.equal(record.type, "EpsilonKernel");
  assert.equal(record.epsilon, 0.1);
  assert.equal(record.dimensions, 2);
  const restored = EpsilonKernel.deserialize(json);
  assert.deepEqual(restored.toArray(), kernel.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(() => EpsilonKernel.deserialize(json, { dimensions: 3 }), TypeError);
  assert.throws(() => EpsilonKernel.deserialize(json, { epsilon: 0.5 }), TypeError);
  assert.throws(() => EpsilonKernel.deserialize("{}"), TypeError);

  const copy = kernel.toArray();
  (copy[0] as number[])[0] = 100;
  assert.deepEqual(kernel.toArray()[0], [0, 0]);

  kernel.clear();
  assert.equal(kernel.size, 0);
  assert.deepEqual(kernel.toArray(), []);
  assert.equal(kernel.validate(), true);

  assert.throws(() => new EpsilonKernel({ dimensions: 2 } as unknown as { dimensions: number; epsilon: number }), TypeError);
  assert.throws(() => new EpsilonKernel({ dimensions: 2, epsilon: -1 }), RangeError);
  assert.throws(() => new EpsilonKernel({ dimensions: 2, epsilon: 0.1, exactThreshold: -1 }), RangeError);

  const widthKernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  widthKernel.build([
    [0, 0],
    [1, 1],
  ]);
  assert.throws(() => widthKernel.width([0, 0]), RangeError);
  assert.throws(() => widthKernel.width([1]), RangeError);

  const corrupt = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  corrupt.build([
    [0, 0],
    [1, 1],
  ]);
  (corrupt as unknown as { _kernel: number[][] })._kernel[0] = [Number.NaN, 0];
  assert.equal(typeof corrupt.validate(), "string");

  const badEpsilon = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  badEpsilon.build([[0, 0]]);
  (badEpsilon as unknown as { epsilon: number }).epsilon = -1;
  assert.equal(typeof badEpsilon.validate(), "string");
});

test("epsilon kernel with a custom metric keeps every distinct point", () => {
  const manhattan = (a: Point, b: Point): number => {
    let sum = 0;
    for (let axis = 0; axis < a.length; axis++) {
      sum += Math.abs((a[axis] as number) - (b[axis] as number));
    }
    return sum;
  };
  const random = seeded(0x42);
  const points: Point[] = [];
  for (let index = 0; index < 400; index++) {
    points.push(randomPoint(random, 2));
  }
  const kernel = new EpsilonKernel({
    dimensions: 2,
    epsilon: 0.5,
    metric: manhattan,
  });
  kernel.build(points);
  assert.equal(kernel.size, points.length);
  assert.equal(kernel.validate(), true);
});

/* ---- Audit regressions (Part 21) ---- */

interface InspectableNode {
  entries: Array<{ point: readonly number[] }> | null;
  left: InspectableNode | null;
  right: InspectableNode | null;
}

function inspectBbd(root: InspectableNode | null): {
  depth: number;
  largestMixedLeaf: number;
} {
  let depth = 0;
  let largestMixedLeaf = 0;
  const stack: Array<[InspectableNode, number]> = root === null ? [] : [[root, 0]];
  while (stack.length > 0) {
    const [node, level] = stack.pop() as [InspectableNode, number];
    depth = Math.max(depth, level);
    if (node.entries !== null) {
      const first = node.entries[0]?.point.join(",");
      const coincident = node.entries.every((entry) => entry.point.join(",") === first);
      if (!coincident) {
        largestMixedLeaf = Math.max(largestMixedLeaf, node.entries.length);
      }
      continue;
    }
    if (node.left !== null) {
      stack.push([node.left, level + 1]);
    }
    if (node.right !== null) {
      stack.push([node.right, level + 1]);
    }
  }
  return { depth, largestMixedLeaf };
}

/** Exponentially clustered 2-D points: every midpoint split separates only a handful of them. */
function clusteredPoints(count: number): Array<[Point, number]> {
  const entries: Array<[Point, number]> = [];
  for (let index = 0; index < count; index++) {
    const level = index % 900;
    const scale = Math.pow(2, -level);
    entries.push([[scale * (1 + (index / count) * 0.5), scale], index]);
  }
  return entries;
}

function countDistanceCalls<T>(index: ApproximateSpatialIndex<T>): { calls: number } {
  const counter = { calls: 0 };
  const target = index as unknown as { distance(a: Point, b: Point): number };
  const original = target.distance.bind(index);
  target.distance = (a: Point, b: Point): number => {
    counter.calls++;
    return original(a, b);
  };
  return counter;
}

test("BUG: BBD-tree keeps logarithmic depth and bounded leaves on clustered input", () => {
  for (const Index of [BBDTree, AnnulusIndex]) {
    const count = 4000;
    const tree = new Index<number>({ dimensions: 2, epsilon: 0.1 });
    tree.build(clusteredPoints(count));
    assert.equal(tree.validate(), true);
    const shape = inspectBbd(
      (tree as unknown as { _root: InspectableNode | null })._root,
    );
    assert.ok(
      shape.largestMixedLeaf <= tree.leafSize,
      `a non-coincident leaf holds ${shape.largestMixedLeaf} entries`,
    );
    assert.ok(
      shape.depth <= 3 * Math.ceil(Math.log(count) / Math.log(1.5)) + 3,
      `depth ${shape.depth} is not logarithmic`,
    );
    const counter = countDistanceCalls(tree);
    for (let query = 0; query < 50; query++) {
      tree.nearest([Math.pow(2, -((query * 17) % 900)), 0]);
    }
    assert.ok(
      counter.calls < 50 * 200,
      `nearest evaluated ${counter.calls} distances for 50 queries over ${count} points`,
    );
  }
});

test("BUG: BBD-tree nearest over coincident points does not scan the whole bucket", () => {
  const tree = new BBDTree<number>({ dimensions: 2, epsilon: 0 });
  const entries: Array<[Point, number]> = [];
  for (let index = 0; index < 20000; index++) {
    entries.push([[1, 1], index]);
  }
  entries.push([[5, 5], 20000]);
  tree.build(entries);
  const counter = countDistanceCalls(tree);
  const result = tree.nearestK([0, 0], 3);
  assert.deepEqual(
    result.map((item) => item.value),
    [0, 1, 2],
  );
  assert.ok(counter.calls < 100, `evaluated ${counter.calls} distances`);
});

function directionalWidth(points: readonly Point[], direction: readonly number[]): number {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    let projection = 0;
    for (let axis = 0; axis < direction.length; axis++) {
      projection += (point[axis] as number) * (direction[axis] as number);
    }
    min = Math.min(min, projection);
    max = Math.max(max, projection);
  }
  return max - min;
}

test("BUG: epsilon kernel keeps (1 - epsilon) width in every direction in three and four dimensions", () => {
  const random = seeded(0x51ab);
  for (const dimensions of [3, 4]) {
    for (const epsilon of [0.05, 0.3, 1]) {
      // A tilted hyperplane slab with a few bumps: the thin width lies along no coordinate axis.
      const normal = Array.from({ length: dimensions }, () => random() - 0.5);
      const length = Math.hypot(...normal);
      for (let axis = 0; axis < dimensions; axis++) {
        normal[axis] = (normal[axis] as number) / length;
      }
      const points: Point[] = [];
      for (let index = 0; index < 700; index++) {
        const point = Array.from({ length: dimensions }, () => (random() * 2 - 1) * 1000);
        let projection = 0;
        for (let axis = 0; axis < dimensions; axis++) {
          projection += (point[axis] as number) * (normal[axis] as number);
        }
        const bump = random() < 0.02 ? random() * 5 : 0;
        points.push(
          point.map((coordinate, axis) => coordinate + (bump - projection) * (normal[axis] as number)),
        );
      }
      const kernel = new EpsilonKernel({ dimensions, epsilon });
      kernel.build(points);
      assert.equal(kernel.validate(), true);
      const core = kernel.toArray();
      const directions: number[][] = [normal];
      for (let axis = 0; axis < dimensions; axis++) {
        directions.push(Array.from({ length: dimensions }, (_, other) => (other === axis ? 1 : 0)));
      }
      for (let index = 0; index < 500; index++) {
        directions.push(Array.from({ length: dimensions }, () => random() - 0.5));
      }
      for (const direction of directions) {
        const exact = directionalWidth(points, direction);
        const approximate = directionalWidth(core, direction);
        assert.ok(
          approximate >= (1 - epsilon) * exact - 1e-9 * 2000,
          `d=${dimensions} eps=${epsilon}: kernel width ${approximate} < (1 - eps) * ${exact}`,
        );
        assert.ok(Math.abs(kernel.width(direction) - approximate / Math.hypot(...direction)) <= 1e-6);
      }
    }
  }
});

test("BUG: epsilon kernel width accepts tiny and huge direction vectors", () => {
  const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  kernel.build([[0, 0], [10, 0], [0, 10], [5, 5]]);
  assert.equal(kernel.width([1e-300, 0]), 10);
  assert.ok(Math.abs(kernel.width([1e300, 1e300]) - 10 / Math.SQRT2) < 1e-9);
  assert.throws(() => kernel.width([0, 0]), RangeError);
});

test("BUG: two-dimensional kernel keeps the exact hull at tiny and huge scales", () => {
  for (const scale of [1e-300, 1e-200, 1, 1e200, 1e300]) {
    const points: Point[] = [[0, 0], [scale, 0], [0, scale], [0.3 * scale, 0.3 * scale]];
    const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0 });
    kernel.build(points);
    assert.deepEqual(kernel.toArray(), [[0, 0], [scale, 0], [0, scale]], `scale ${scale}`);
    assert.equal(kernel.width([0, 1]), scale);
  }
});

test("BUG: minimumEnclosingBall stays finite near the double range limit", () => {
  const big = 1.5e308;
  const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
  kernel.build([[-big, 0], [big, 0], [0, big], [0, -big], [1, 1]]);
  const ball = kernel.minimumEnclosingBall();
  assert.ok(ball !== undefined);
  assert.ok(ball.center.every((coordinate) => Number.isFinite(coordinate)));
  assert.ok(Number.isFinite(ball.radius));
  assert.ok(ball.radius >= big && ball.radius <= big * 1.2);
});

test("BUG: deserialize reports malformed payloads with TypeError", () => {
  const base = { version: 1, dimensions: 2, epsilon: 0.1, entries: [] };
  for (const variant of variants) {
    for (const payload of [
      { ...base, type: variant.type, epsilon: -1 },
      { ...base, type: variant.type, leafSize: 0 },
      { ...base, type: variant.type, entries: [[[1], "a"]] },
    ]) {
      assert.throws(() => variant.deserialize(payload), TypeError, JSON.stringify(payload));
    }
  }
  for (const payload of [
    { type: "BBDTree", version: 1, dimensions: 2, epsilon: 0.1, maxDepth: 0, entries: [] },
    { type: "AnnulusIndex", version: 1, dimensions: 2, epsilon: 0.1, maxDepth: -3, entries: [] },
  ]) {
    assert.throws(
      () => (payload.type === "BBDTree" ? BBDTree : AnnulusIndex).deserialize(payload),
      TypeError,
    );
  }
  const kernelBase = { type: "EpsilonKernel", version: 1, dimensions: 2, epsilon: 0.1 };
  assert.throws(() => EpsilonKernel.deserialize({ ...kernelBase, epsilon: -1, points: [] }), TypeError);
  assert.throws(() => EpsilonKernel.deserialize({ ...kernelBase, points: [[1]] }), TypeError);
});

test("BUG: EpsilonKernel.deserialize rejects duplicate kernel points", () => {
  assert.throws(
    () =>
      EpsilonKernel.deserialize({
        type: "EpsilonKernel",
        version: 1,
        dimensions: 2,
        epsilon: 0.1,
        points: [[1, 1], [1, 1]],
      }),
    TypeError,
  );
});

test("BUG: insert/delete churn compacts tombstones", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.1);
    index.insert([-1, -1], "keep");
    for (let step = 0; step < 5000; step++) {
      index.insert([step, step], `v${step}`);
      assert.equal(index.delete([step, step], `v${step}`), true);
    }
    const stored = (index as unknown as { entries: unknown[] }).entries.length;
    assert.ok(stored <= 64, `${variant.name} keeps ${stored} entries for size ${index.size}`);
    assert.deepEqual(index.toArray(), ["keep"]);
    assert.equal(index.nearest([0, 0])?.value, "keep");
    assert.equal(index.validate(), true);
  }
});

test("BUG: validate detects a corrupted delete index", () => {
  for (const variant of variants) {
    const index = variant.create(2, 0.1);
    index.insert([1, 1], "a");
    index.insert([2, 2], "b");
    assert.equal(index.validate(), true);
    (index as unknown as { _byPoint: Map<string, unknown> })._byPoint.clear();
    assert.equal(typeof index.validate(), "string", variant.name);
  }
});

interface KdNodeShape {
  entries: unknown[] | null;
  left: KdNodeShape | null;
  right: KdNodeShape | null;
}

/** Node count, leaf count, largest bucket and depth of an approximate kd-tree, read from `_root`. */
function inspectKd(tree: ApproximateKdTree<unknown>): {
  nodes: number;
  leaves: number;
  largestLeaf: number;
  depth: number;
} {
  const root = (tree as unknown as { _root: KdNodeShape | null })._root;
  let nodes = 0;
  let leaves = 0;
  let largestLeaf = 0;
  let depth = 0;
  const stack: Array<[KdNodeShape, number]> = root === null ? [] : [[root, 1]];
  while (stack.length > 0) {
    const [node, level] = stack.pop() as [KdNodeShape, number];
    nodes++;
    depth = Math.max(depth, level);
    const bucket = Array.isArray(node.entries) ? node.entries.length : 1;
    if (node.left === null && node.right === null) {
      leaves++;
    }
    if (node.left === null && node.right === null || Array.isArray(node.entries)) {
      largestLeaf = Math.max(largestLeaf, bucket);
    }
    if (node.left !== null) {
      stack.push([node.left, level + 1]);
    }
    if (node.right !== null) {
      stack.push([node.right, level + 1]);
    }
  }
  return { nodes, leaves, largestLeaf, depth };
}

test("BUG: ApproximateKdTree honours leafSize with leaf buckets", () => {
  const random = seeded(0x1eaf);
  const count = 1000;
  const entries: Array<[Point, number]> = [];
  for (let index = 0; index < count; index++) {
    entries.push([randomPoint(random, 2), index]);
  }
  for (const leafSize of [1, 3, 8, 32]) {
    const tree = new ApproximateKdTree<number>({ dimensions: 2, epsilon: 0.1, leafSize });
    tree.build(entries);
    assert.equal(tree.validate(), true);
    const shape = inspectKd(tree as ApproximateKdTree<unknown>);
    const minimumBucket = Math.ceil(leafSize / 2);
    assert.ok(shape.largestLeaf <= leafSize, `leaf holds ${shape.largestLeaf} > ${leafSize}`);
    assert.ok(
      shape.leaves <= Math.ceil(count / minimumBucket),
      `leafSize ${leafSize}: ${shape.leaves} leaves for ${count} points`,
    );
    assert.ok(shape.nodes < 2 * shape.leaves, `leafSize ${leafSize}: ${shape.nodes} nodes`);
    assert.ok(
      shape.depth <= Math.ceil(Math.log2(count / leafSize)) + 1,
      `leafSize ${leafSize}: depth ${shape.depth}`,
    );
  }
  // Under the old one-point-per-node tree a 1000-point build with leafSize 8 had 1000 nodes.
  const tree = new ApproximateKdTree<number>({ dimensions: 2, epsilon: 0.1, leafSize: 8 });
  tree.build(entries);
  assert.ok(inspectKd(tree as ApproximateKdTree<unknown>).nodes < count / 2);
});

test("ApproximateKdTree validate rejects an overfull leaf or a needless split", () => {
  const entries: Array<[Point, string]> = [];
  for (let index = 0; index < 40; index++) {
    entries.push([[index, (index * 7) % 13], `p${index}`]);
  }
  const overfull = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 8 });
  overfull.build(entries);
  assert.equal(overfull.validate(), true);
  (overfull as unknown as { leafSize: number }).leafSize = 2;
  assert.match(String(overfull.validate()), /leaf holds/);

  const needless = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 8 });
  needless.build(entries);
  (needless as unknown as { leafSize: number }).leafSize = 64;
  assert.match(String(needless.validate()), /fit in one leaf/);

  const order = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 8 });
  order.build(entries);
  const root = (order as unknown as { _root: KdNodeShape })._root;
  let leaf = root;
  while (leaf.entries === null) {
    leaf = leaf.left as KdNodeShape;
  }
  (leaf.entries as unknown[]).reverse();
  assert.match(String(order.validate()), /insertion order/);
});

test("ApproximateKdTree serializes leafSize and loads payloads without it", () => {
  const tree = new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.2, leafSize: 3 });
  for (let index = 0; index < 20; index++) {
    tree.insert([index % 5, Math.floor(index / 5)], `v${index}`);
  }
  const json = tree.serialize();
  assert.equal(JSON.parse(json).leafSize, 3);
  const restored = ApproximateKdTree.deserialize<string>(json);
  assert.equal(restored.leafSize, 3);
  assert.equal(restored.validate(), true);
  restored.nearest([0, 0]);
  assert.ok(inspectKd(restored as ApproximateKdTree<unknown>).largestLeaf <= 3);
  assert.deepEqual(restored.toArray(), tree.toArray());

  const legacy = JSON.parse(json) as Record<string, unknown>;
  delete legacy.leafSize;
  const old = ApproximateKdTree.deserialize<string>(JSON.stringify(legacy));
  assert.equal(old.leafSize, 8);
  assert.equal(old.validate(), true);
  assert.deepEqual(old.toArray(), tree.toArray());
  assert.throws(
    () => ApproximateKdTree.deserialize<string>(json, { leafSize: 4 }),
    TypeError,
  );
});

test("ApproximateKdTree with leaf buckets matches brute force across dimensions, epsilons and scales", () => {
  const random = seeded(0xb0c4e7);
  for (const dimensions of [1, 2, 3, 4]) {
    for (const scale of [1e-200, 1, 1e150]) {
      for (const leafSize of [1, 4, 8]) {
        const points: Point[] = [];
        const values: string[] = [];
        for (let index = 0; index < 150; index++) {
          // Draw from a coarse lattice so duplicates and ties are common.
          const point =
            index % 5 === 4 && index > 0
              ? [...(points[index - 3] as Point)]
              : Array.from({ length: dimensions }, () => Math.floor(random() * 12) * scale);
          points.push(point as unknown as Point);
          values.push(`p${index}`);
        }
        for (const epsilon of [0, 0.1, 1]) {
          const tree = new ApproximateKdTree<string>({ dimensions, epsilon, leafSize });
          tree.build(points.map((point, position) => [point, values[position] as string]));
          assert.equal(tree.validate(), true);
          const label = `d=${dimensions} scale=${scale} leaf=${leafSize} eps=${epsilon}`;
          for (let query = 0; query < 12; query++) {
            const center = Array.from(
              { length: dimensions },
              () => (random() * 14 - 1) * scale,
            ) as unknown as Point;
            const exactK = bruteNearest(points, values, center, 6);
            const actualK = tree.nearestK(center, 6);
            assert.equal(actualK.length, 6, label);
            actualK.forEach((candidate, position) => {
              const truth = exactK[position] as { value: string; distance: number };
              if (epsilon === 0) {
                assert.equal(candidate.value, truth.value, `${label}: exact k-NN #${position}`);
                assert.equal(candidate.distance, truth.distance, label);
                assert.equal(candidate.errorBound, 1, label);
              } else {
                assert.ok(
                  candidate.distance <= (1 + epsilon) * truth.distance * (1 + 1e-12),
                  `${label}: kth ${position} ratio ${candidate.distance / truth.distance}`,
                );
              }
            });
            for (let position = 1; position < actualK.length; position++) {
              const before = actualK[position - 1] as { distance: number };
              assert.ok(before.distance <= (actualK[position] as { distance: number }).distance);
            }

            const half = (random() * 4 + 0.5) * scale;
            const box: Bounds = {
              min: (center as number[]).map((c) => c - half) as unknown as Point,
              max: (center as number[]).map((c) => c + half) as unknown as Point,
            };
            const exactBox = values.filter((_, index) => inBox(points[index] as Point, box));
            const found = tree.search(box);
            if (epsilon === 0) {
              assert.deepEqual(found, exactBox, `${label}: exact search`);
            } else {
              const widened = expandBounds(box, epsilon, dimensions);
              const expectedWide = values.filter((_, index) =>
                inBox(points[index] as Point, widened),
              );
              const foundSet = new Set(found);
              for (const value of exactBox) {
                assert.ok(foundSet.has(value), `${label}: search omitted ${value}`);
              }
              const wideSet = new Set(expectedWide);
              for (const value of found) {
                assert.ok(wideSet.has(value), `${label}: ${value} lies outside the widened box`);
              }
              assert.deepEqual(
                found,
                expectedWide.filter((value) => foundSet.has(value)),
                `${label}: search results are not in insertion order or repeat`,
              );
            }

            const inner = half * 0.5;
            const outer = half * 2;
            assert.deepEqual(
              tree.annulus(center, inner, outer),
              bruteAnnulus(points, values, center, inner, outer),
              `${label}: annulus`,
            );
          }
        }
      }
    }
  }
});

/** Counts coordinate reads of every stored point, i.e. per-point containment and distance tests. */
function countCoordinateReads(index: ApproximateSpatialIndex<unknown>): { reads: number } {
  const counter = { reads: 0 };
  const entries = (index as unknown as { entries: Array<{ point: number[] }> }).entries;
  for (const entry of entries) {
    const point = entry.point;
    entry.point = new Proxy(point, {
      get(target, property, receiver) {
        if (typeof property === "string" && /^\d+$/.test(property)) {
          counter.reads++;
        }
        return Reflect.get(target, property, receiver);
      },
    });
  }
  return counter;
}

test("BUG: approximate box search prunes on the exact box, not the widened one", () => {
  // Every point but one sits around the widened boundary x = 20.6 of the query [0, 10.3]^2 with
  // epsilon 1, so the old search (which pruned against the widened box) opened every cell
  // crossing that boundary and tested each point in it. Cells that miss the exact box need not
  // be opened at all.
  const random = seeded(0xba4d);
  const entries: Array<[Point, number]> = [[[5, 5], 0]];
  for (let index = 1; index <= 2000; index++) {
    entries.push([[19.6 + 2 * random(), 10.3 * random()], index]);
  }
  const bounds: Bounds = { min: [0, 0], max: [10.3, 10.3] };
  for (const index of [
    new BBDTree<number>({ dimensions: 2, epsilon: 1 }),
    new AnnulusIndex<number>({ dimensions: 2, epsilon: 1 }),
    new ApproximateKdTree<number>({ dimensions: 2, epsilon: 1 }),
  ]) {
    index.build(entries);
    index.search(bounds);
    const counter = countCoordinateReads(index as ApproximateSpatialIndex<unknown>);
    const found = index.search(bounds);
    assert.ok(found.includes(0), "the exact-inside point is reported");
    for (const value of found) {
      const point = (entries[value] as [Point, number])[0];
      assert.ok((point[0] as number) <= 20.6, "every reported point lies in the widened box");
    }
    assert.ok(
      counter.reads < 200,
      `${index.constructor.name} read ${counter.reads} coordinates for a box holding one point`,
    );
  }
});
