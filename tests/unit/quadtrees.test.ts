import test from "node:test";
import assert from "node:assert/strict";

import {
  LinearQuadtree,
  Octree,
  PointQuadtree,
  PRQuadtree,
  RegionQuadtree,
  euclideanDistance,
} from "../../src/index.ts";
import type {
  Bounds,
  Point,
  Quadtree,
  QuadtreeOptions,
} from "../../src/index.ts";

interface QuadtreeVariant {
  readonly name: string;
  readonly type: string;
  readonly dimensions: 2 | 3;
  readonly bounds: Bounds;
  create(options?: Partial<QuadtreeOptions>): Quadtree<string>;
  deserialize(json: unknown): Quadtree<string>;
}

const twoDimensionalBounds: Bounds = {
  min: [0, 0],
  max: [16, 16],
};

const threeDimensionalBounds: Bounds = {
  min: [0, 0, 0],
  max: [16, 16, 16],
};

const variants: QuadtreeVariant[] = [
  {
    name: "RegionQuadtree",
    type: "RegionQuadtree",
    dimensions: 2,
    bounds: twoDimensionalBounds,
    create: (options) =>
      new RegionQuadtree<string>({
        dimensions: 2,
        bounds: twoDimensionalBounds,
        ...options,
      }),
    deserialize: (json) => RegionQuadtree.deserialize<string>(json),
  },
  {
    name: "PointQuadtree",
    type: "PointQuadtree",
    dimensions: 2,
    bounds: twoDimensionalBounds,
    create: (options) =>
      new PointQuadtree<string>({
        dimensions: 2,
        bounds: twoDimensionalBounds,
        ...options,
      }),
    deserialize: (json) => PointQuadtree.deserialize<string>(json),
  },
  {
    name: "PRQuadtree",
    type: "PRQuadtree",
    dimensions: 2,
    bounds: twoDimensionalBounds,
    create: (options) =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: twoDimensionalBounds,
        ...options,
      }),
    deserialize: (json) => PRQuadtree.deserialize<string>(json),
  },
  {
    name: "LinearQuadtree",
    type: "LinearQuadtree",
    dimensions: 2,
    bounds: twoDimensionalBounds,
    create: (options) =>
      new LinearQuadtree<string>({
        dimensions: 2,
        bounds: twoDimensionalBounds,
        ...options,
      }),
    deserialize: (json) => LinearQuadtree.deserialize<string>(json),
  },
  {
    name: "Octree",
    type: "Octree",
    dimensions: 3,
    bounds: threeDimensionalBounds,
    create: (options) =>
      new Octree<string>({
        dimensions: 3,
        bounds: threeDimensionalBounds,
        ...options,
      }),
    deserialize: (json) => Octree.deserialize<string>(json),
  },
];

interface ModelEntry {
  point: number[];
  value: string;
  seq: number;
  active: boolean;
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function inBox(point: Point, box: Bounds): boolean {
  for (let axis = 0; axis < point.length; axis++) {
    if (
      (point[axis] as number) < (box.min[axis] as number) ||
      (point[axis] as number) > (box.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function sortedByDistance(
  entries: readonly ModelEntry[],
  point: Point,
): Array<{ value: string; distance: number; seq: number }> {
  return entries
    .map((entry) => ({
      value: entry.value,
      distance: euclideanDistance(point, entry.point),
      seq: entry.seq,
    }))
    .sort((a, b) => a.distance - b.distance || a.seq - b.seq);
}

function assertQueryParity(
  index: Quadtree<string>,
  model: readonly ModelEntry[],
  label: string,
): void {
  const live = model.filter((entry) => entry.active);
  assert.equal(index.size, live.length, `${label}: size`);
  assert.deepEqual(
    index.toArray(),
    live.map((entry) => entry.value),
    `${label}: toArray`,
  );

  const dimensions = index.dimensions;
  const boxes: Bounds[] =
    dimensions === 2
      ? [
          { min: [0, 0], max: [4, 4] },
          { min: [3, 2], max: [9, 8] },
          { min: [16, 16], max: [16, 16] },
          { min: [7, 7], max: [15, 15] },
        ]
      : [
          { min: [0, 0, 0], max: [5, 5, 5] },
          { min: [4, 4, 4], max: [11, 11, 11] },
          { min: [16, 16, 16], max: [16, 16, 16] },
        ];
  for (const box of boxes) {
    assert.deepEqual(
      index.search(box),
      live
        .filter((entry) => inBox(entry.point, box))
        .map((entry) => entry.value),
      `${label}: search(${JSON.stringify(box)})`,
    );
  }

  const queries: Point[] =
    dimensions === 2
      ? [
          [0, 0],
          [4, 5],
          [15, 15],
        ]
      : [
          [0, 0, 0],
          [7, 8, 9],
          [16, 16, 16],
        ];
  for (const query of queries) {
    const expected = sortedByDistance(live, query);
    for (const k of [1, 3, 100]) {
      assert.deepEqual(
        index.nearest(query, k),
        expected.slice(0, k).map(({ value, distance }) => ({
          value,
          distance,
        })),
        `${label}: nearest(${JSON.stringify(query)}, ${k})`,
      );
    }
    for (const radius of [0, 3.5]) {
      assert.deepEqual(
        index.range(query, radius),
        expected
          .filter((candidate) => candidate.distance <= radius)
          .map(({ value, distance }) => ({ value, distance })),
        `${label}: range(${JSON.stringify(query)}, ${radius})`,
      );
    }
  }
  assert.equal(index.validate(), true, `${label}: validate`);
  assert.ok(index.depth <= index.maxDepth, `${label}: depth bound`);
}

test("quadtrees share the point-index contract", () => {
  for (const variant of variants) {
    const index = variant.create();
    assert.equal(index.dimensions, variant.dimensions);
    assert.equal(index.maxDepth, 16);
    assert.equal(index.leafCapacity, 4);
    assert.equal(index.depth, 0, `${variant.name}: empty depth`);
    assert.equal(index.size, 0, `${variant.name}: empty size`);
    assert.equal(index.isEmpty(), true, `${variant.name}: empty`);
    assert.equal(index.validate(), true, `${variant.name}: empty validate`);
    assert.deepEqual(index.toArray(), [], `${variant.name}: empty array`);
    const emptyOrigin: Point =
      variant.dimensions === 2 ? [0, 0] : [0, 0, 0];
    assert.deepEqual(
      index.nearest(emptyOrigin),
      [],
      `${variant.name}: empty nearest`,
    );
    assert.deepEqual(
      index.range(emptyOrigin, 1),
      [],
      `${variant.name}: empty range`,
    );

    const max = 16;
    const points: Point[] =
      variant.dimensions === 2
        ? [
            [1, 2],
            [4, 5],
            [2, 8],
            [7, 1],
            [3, 3],
            [1, 2],
            [max, max],
          ]
        : [
            [1, 2, 3],
            [4, 5, 6],
            [2, 8, 1],
            [7, 1, 9],
            [3, 3, 3],
            [1, 2, 3],
            [max, max, max],
          ];
    points.forEach((point, position) => {
      index.insert(point, `v${position}`);
    });
    assert.equal(index.size, points.length, `${variant.name}: inserted size`);
    assert.deepEqual(
      index.toArray(),
      points.map((_point, position) => `v${position}`),
      `${variant.name}: insertion order`,
    );
    assert.deepEqual(
      [...index],
      points.map((_point, position) => `v${position}`),
      `${variant.name}: iterator`,
    );
    assert.equal(index.validate(), true, `${variant.name}: populated validate`);

    const box: Bounds =
      variant.dimensions === 2
        ? { min: [0, 0], max: [3, 3] }
        : { min: [0, 0, 0], max: [3, 3, 3] };
    assert.deepEqual(
      index.search(box),
      variant.dimensions === 2
        ? ["v0", "v4", "v5"]
        : ["v0", "v4", "v5"],
      `${variant.name}: closed box search`,
    );

    const origin: Point =
      variant.dimensions === 2 ? [1, 2] : [1, 2, 3];
    assert.deepEqual(
      index.nearest(origin, 3).map((result) => result.value),
      ["v0", "v5", "v4"],
      `${variant.name}: nearest order and duplicate ties`,
    );
    assert.equal(
      index.nearest(origin, 1)[0]?.distance,
      0,
      `${variant.name}: nearest distance`,
    );

    assert.equal(index.delete(origin, "missing"), false);
    assert.equal(index.delete(origin, "v0"), true);
    assert.equal(index.delete(origin), true);
    assert.equal(index.delete(origin), false);
    assert.equal(index.size, points.length - 2);
    assert.equal(index.validate(), true, `${variant.name}: delete validate`);

    const json = index.serialize();
    const record = JSON.parse(json) as {
      type?: unknown;
      version?: unknown;
      bounds?: unknown;
      maxDepth?: unknown;
      leafCapacity?: unknown;
    };
    assert.equal(record.type, variant.type);
    assert.equal(record.version, 1);
    assert.deepEqual(record.bounds, variant.bounds);
    assert.equal(record.maxDepth, 16);
    assert.equal(record.leafCapacity, 4);
    const restored = variant.deserialize(json);
    assert.equal(restored.size, index.size);
    assert.deepEqual(restored.toArray(), index.toArray());
    assert.equal(restored.validate(), true);
    assert.deepEqual(restored.bounds, index.bounds);

    index.clear();
    assert.equal(index.size, 0);
    assert.equal(index.depth, 0);
    assert.deepEqual(index.toArray(), []);
    assert.equal(index.validate(), true);
  }
});

test("quadtrees validate options, universes, arguments, and payloads", () => {
  assert.throws(
    () => new PRQuadtree<string>({ dimensions: 2 } as QuadtreeOptions),
    TypeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        maxDepth: 1.5,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        maxDepth: -1,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        maxDepth: 31,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        leafCapacity: 0,
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        leafCapacity: 2.5,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [10, 10] },
        metric: 1 as never,
      }),
    TypeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 3,
        bounds: { min: [0, 0, 0], max: [1, 1, 1] },
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new Octree<string>({
        dimensions: 2,
        bounds: { min: [0, 0], max: [1, 1] },
      }),
    RangeError,
  );
  assert.throws(
    () =>
      new PRQuadtree<string>({
        dimensions: 2,
        bounds: { min: [5, 0], max: [1, 10] },
      }),
    RangeError,
  );

  for (const variant of variants) {
    const index = variant.create();
    const outside: Point =
      variant.dimensions === 2 ? [-1, 0] : [-1, 0, 0];
    const origin: Point = variant.dimensions === 2 ? [0, 0] : [0, 0, 0];
    const nan: Point =
      variant.dimensions === 2
        ? [Number.NaN, 0]
        : [Number.NaN, 0, 0];
    assert.throws(
      () => index.insert(outside, "outside"),
      RangeError,
      `${variant.name}: outside insert`,
    );
    assert.throws(
      () =>
        index.insert(
          (variant.dimensions === 2 ? [1, 2, 3] : [1, 2]) as Point,
          "wrong dimension",
        ),
      RangeError,
      `${variant.name}: dimension insert`,
    );
    assert.throws(
      () => index.insert(nan, "nan"),
      TypeError,
      `${variant.name}: non-finite insert`,
    );
    index.insert(
      variant.dimensions === 2 ? [16, 16] : [16, 16, 16],
      "boundary",
    );
    assert.deepEqual(
      index.search(variant.bounds),
      ["boundary"],
      `${variant.name}: closed universe boundary`,
    );
    assert.throws(() => index.nearest(origin, -1), RangeError);
    assert.deepEqual(index.nearest(origin, 0), []);
    assert.throws(
      () =>
        index.build([
          [variant.dimensions === 2 ? [20, 0] : [20, 0, 0], "outside"],
        ]),
      RangeError,
      `${variant.name}: outside build`,
    );
    assert.equal(index.validate(), true);

    assert.throws(() => variant.deserialize("{"), TypeError);
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 9,
            dimensions: variant.dimensions,
            bounds: variant.bounds,
            maxDepth: 16,
            leafCapacity: 4,
            entries: [],
          }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            dimensions: 4,
            bounds: { min: [0, 0, 0, 0], max: [1, 1, 1, 1] },
            maxDepth: 16,
            leafCapacity: 4,
            entries: [],
          }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            dimensions: variant.dimensions,
            bounds: variant.bounds,
            maxDepth: "deep",
            leafCapacity: 4,
            entries: [],
          }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            dimensions: variant.dimensions,
            bounds: variant.bounds,
            maxDepth: 16,
            leafCapacity: 4,
            entries: [[[20, 0], "outside"]],
          }),
        ),
      RangeError,
    );
  }
});

test("quadtrees match a linear model over randomized operations", () => {
  const steps = 300;
  const random = seeded(0x18_0000);
  for (const variant of variants) {
    const index = variant.create({ maxDepth: 8, leafCapacity: 2 });
    const model: ModelEntry[] = [];
    for (let step = 0; step < steps; step++) {
      const point =
        variant.dimensions === 2
          ? [
              Math.floor(random() * 17),
              Math.floor(random() * 17),
            ]
          : [
              Math.floor(random() * 17),
              Math.floor(random() * 17),
              Math.floor(random() * 17),
            ];
      const choice = random();
      if (choice < 0.55) {
        const value = `v${step}`;
        index.insert(point, value);
        model.push({
          point: [...point],
          value,
          seq: step,
          active: true,
        });
      } else if (choice < 0.78) {
        const live = model.filter((entry) => entry.active);
        let target = point;
        let value: string | undefined;
        if (live.length > 0 && random() < 0.8) {
          const entry = live[
            Math.floor(random() * live.length)
          ] as ModelEntry;
          target = entry.point;
          if (random() < 0.5) {
            value = entry.value;
          }
        }
        const victim = model.find(
          (entry) =>
            entry.active &&
            entry.point.every(
              (coordinate, axis) => coordinate === target[axis],
            ) &&
            (value === undefined || entry.value === value),
        );
        if (victim !== undefined) {
          victim.active = false;
        }
        assert.equal(
          index.delete(target, value),
          victim !== undefined,
          `${variant.name} step ${step}: delete`,
        );
      }
      if (step % 25 === 0) {
        assertQueryParity(index, model, `${variant.name} step ${step}`);
      } else {
        assert.equal(
          index.validate(),
          true,
          `${variant.name} step ${step}: validate`,
        );
      }
    }
    assertQueryParity(index, model, `${variant.name} final`);
  }
});

test("degenerate quadtree distributions respect maxDepth", () => {
  for (const variant of variants.slice(0, 4)) {
    const index = variant.create({ maxDepth: 4, leafCapacity: 1 });
    const base: Point = variant.dimensions === 2 ? [5, 5] : [5, 5, 5];
    for (let indexValue = 0; indexValue < 60; indexValue++) {
      index.insert(base, `duplicate-${indexValue}`);
    }
    for (let indexValue = 0; indexValue < 40; indexValue++) {
      index.insert([indexValue % 17, 6], `collinear-${indexValue}`);
    }
    assert.equal(index.size, 100);
    assert.equal(index.validate(), true, `${variant.name}: degenerate validate`);
    assert.ok(index.depth <= 4, `${variant.name}: degenerate depth bound`);
    assert.equal(
      index.nearest(base, 100).length,
      100,
      `${variant.name}: degenerate nearest`,
    );
    assert.deepEqual(
      index.search({ min: [5, 5], max: [5, 5] }),
      Array.from({ length: 60 }, (_value, position) => `duplicate-${position}`),
      `${variant.name}: duplicate point query`,
    );
  }
});

test("linear and PR quadtrees return identical results", () => {
  const random = seeded(0x18_1000);
  const pr = new PRQuadtree<string>({
    dimensions: 2,
    bounds: twoDimensionalBounds,
    maxDepth: 8,
    leafCapacity: 3,
  });
  const linear = new LinearQuadtree<string>({
    dimensions: 2,
    bounds: twoDimensionalBounds,
    maxDepth: 8,
    leafCapacity: 3,
  });
  const points: Point[] = [];
  for (let index = 0; index < 500; index++) {
    const point: Point = [
      random() * 16,
      random() * 16,
    ];
    points.push(point);
    pr.insert(point, `v${index}`);
    linear.insert(point, `v${index}`);
  }
  for (let query = 0; query < 40; query++) {
    const point: Point = [random() * 16, random() * 16];
    const box: Bounds = {
      min: [point[0] as number, point[1] as number],
      max: [
        (point[0] as number) + 4,
        (point[1] as number) + 4,
      ],
    };
    assert.deepEqual(linear.search(box), pr.search(box));
    assert.deepEqual(linear.nearest(point, 20), pr.nearest(point, 20));
    assert.deepEqual(linear.range(point, 5), pr.range(point, 5));
  }
  assert.deepEqual(linear.toArray(), pr.toArray());
  assert.deepEqual(
    linear.codesInOrder(),
    [...linear.codesInOrder()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
  );
  assert.equal(linear.validate(), true);
  assert.equal(pr.validate(), true);
});

test("validate reports deliberate structural corruption", () => {
  const bucket = new PRQuadtree<string>({
    dimensions: 2,
    bounds: twoDimensionalBounds,
    leafCapacity: 1,
  });
  bucket.insert([1, 1], "a");
  bucket.insert([14, 14], "b");
  const bucketRoot = (
    bucket as unknown as {
      root: {
        children: Array<{
          bounds: { min: number[]; max: number[] };
          entries: Array<{ point: number[] }>;
        }> | null;
      };
    }
  ).root;
  assert.notEqual(bucketRoot.children, null);
  const child = bucketRoot.children?.[0];
  assert.ok(child);
  child.bounds.min[0] = -100;
  assert.equal(typeof bucket.validate(), "string");

  const pointTree = new PointQuadtree<string>({
    dimensions: 2,
    bounds: twoDimensionalBounds,
    leafCapacity: 1,
  });
  pointTree.insert([2, 2], "a");
  pointTree.insert([12, 12], "b");
  const pointRoot = (
    pointTree as unknown as { root: { entry: { point: number[] } } }
  ).root;
  pointRoot.entry.point[0] = 100;
  assert.equal(typeof pointTree.validate(), "string");

  const linear = new LinearQuadtree<string>({
    dimensions: 2,
    bounds: twoDimensionalBounds,
  });
  linear.insert([3, 4], "a");
  const cell = (
    linear as unknown as {
      cells: Map<bigint, { entries: Array<{ point: number[] }> }>;
    }
  ).cells.values().next().value;
  assert.ok(cell);
  (cell.entries[0] as { point: number[] }).point[0] = 15;
  assert.equal(typeof linear.validate(), "string");
});

test("quadtrees accept a custom metric for nearest and range queries", () => {
  const manhattan = (a: Point, b: Point): number => {
    let sum = 0;
    for (let axis = 0; axis < a.length; axis++) {
      sum += Math.abs((a[axis] as number) - (b[axis] as number));
    }
    return sum;
  };
  for (const variant of variants) {
    const index = variant.create({ metric: manhattan });
    const points: Point[] =
      variant.dimensions === 2
        ? [
            [1, 2],
            [4, 5],
            [2, 8],
            [7, 1],
          ]
        : [
            [1, 2, 3],
            [4, 5, 6],
            [2, 8, 1],
            [7, 1, 9],
          ];
    points.forEach((point, position) => index.insert(point, `v${position}`));
    const query: Point = variant.dimensions === 2 ? [3, 4] : [3, 4, 5];
    const expected = points
      .map((point, position) => ({
        value: `v${position}`,
        distance: manhattan(query, point),
        seq: position,
      }))
      .sort((a, b) => a.distance - b.distance || a.seq - b.seq);
    assert.deepEqual(
      index.nearest(query, 2),
      expected.slice(0, 2).map(({ value, distance }) => ({
        value,
        distance,
      })),
      `${variant.name}: custom metric nearest`,
    );
    assert.deepEqual(
      index.range(query, 4),
      expected
        .filter((candidate) => candidate.distance <= 4)
        .map(({ value, distance }) => ({ value, distance })),
      `${variant.name}: custom metric range`,
    );
    assert.equal(index.validate(), true);
  }
});
