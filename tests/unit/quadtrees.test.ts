import test from "node:test";
import assert from "node:assert/strict";

import {
  LinearQuadtree,
  Octree,
  PointQuadtree,
  PRQuadtree,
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
      TypeError,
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
  for (const variant of variants.filter((v) => v.dimensions === 2)) {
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

/* ---- Phase 6 mid-point audit (2026-12-01): failing tests that pin confirmed bugs ---- */

test("BUG: nearest/range prune a cell whose boundary point is exactly at the threshold", () => {
  for (const Ctor of [PRQuadtree]) {
    const tree = new Ctor<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] }, leafCapacity: 1 });
    tree.insert([8, 8], "first"); // distance sqrt(13) from [6, 5]
    tree.insert([4, 8], "second"); // also distance sqrt(13)
    tree.insert([1, 1], "far");
    assert.deepEqual(tree.nearest([6, 5], 1).map((r) => r.value), ["first"], `${Ctor.name}: tie must go to the earlier insertion`);
    assert.deepEqual(tree.range([6, 5], Math.sqrt(13)).map((r) => r.value), ["first", "second"], `${Ctor.name}: closed radius must include both`);
  }
  const point = new PointQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  for (const [index, p] of [[11, 2], [14, 0], [13, 8], [13, 2]].entries()) point.insert(p, `p${index}`);
  assert.deepEqual(point.range([1, 0], Math.sqrt(148)).map((r) => r.value), ["p0", "p3"]); // both at sqrt(148)
  const octree = new Octree<string>({ dimensions: 3, bounds: { min: [0, 0, 0], max: [16, 16, 16] }, leafCapacity: 1 });
  octree.insert([8, 8, 8], "a");
  octree.insert([0, 0, 0], "b");
  assert.deepEqual(octree.range([7, 7, 7], Math.sqrt(3)).map((r) => r.value), ["a"]);
});

test("BUG: LinearQuadtree validate fails for a valid finite universe whose span overflows", () => {
  const tree = new LinearQuadtree<string>({ dimensions: 2, bounds: { min: [-1.7e308, -1.7e308], max: [1.7e308, 1.7e308] } });
  tree.insert([1e308, 1e308], "a");
  assert.equal(tree.validate(), true);
});

test("BUG: quadtree deserialize throws TypeError (not RangeError) for malformed payloads", () => {
  const tree = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  tree.insert([1, 1], "a");
  const record = JSON.parse(tree.serialize()) as Record<string, unknown>;
  assert.throws(() => PRQuadtree.deserialize({ ...record, maxDepth: 99 }), TypeError);
  assert.throws(() => PRQuadtree.deserialize({ ...record, leafCapacity: 0 }), TypeError);
  assert.throws(() => PRQuadtree.deserialize({ ...record, entries: [[[99, 99], "z"]] }), TypeError);
});

test("BUG: PRQuadtree keeps empty subdivisions after deletes (space not O(n))", () => {
  const tree = new PRQuadtree<number>({ dimensions: 2, bounds: { min: [0, 0], max: [1024, 1024] }, leafCapacity: 1 });
  for (let i = 0; i < 256; i++) tree.insert([(i % 16) * 64 + 1, Math.floor(i / 16) * 64 + 1], i);
  for (let i = 1; i < 256; i++) tree.delete([(i % 16) * 64 + 1, Math.floor(i / 16) * 64 + 1]);
  const countNodes = (node: { children: unknown[] | null } | null): number =>
    node === null ? 0 : 1 + (node.children ?? []).reduce<number>((s, c) => s + countNodes(c as { children: unknown[] | null }), 0);
  const root = (tree as unknown as { root: { children: unknown[] | null } | null }).root;
  assert.equal(countNodes(root), 1, "one live point must fit in a single leaf");
});

test("BUG: deleted quadtree entries are retained as tombstones forever (space and delete cost grow with history)", () => {
  for (const Ctor of [PRQuadtree, PointQuadtree, LinearQuadtree]) {
    const tree = new Ctor<number>({ dimensions: 2, bounds: { min: [0, 0], max: [100, 100] } });
    for (let step = 0; step < 5_000; step++) {
      tree.insert([step % 100, (step * 7) % 100], step);
      tree.delete([step % 100, (step * 7) % 100], step);
    }
    assert.equal(tree.size, 0);
    const stored = (tree as unknown as { entries: unknown[] }).entries.length;
    assert.ok(stored <= 64, `${Ctor.name}: ${stored} retained entries for size 0`);
  }
});

/* ---- Phase 6 re-audit (2026-12-01): failing tests for regressions introduced by the first fix round ---- */

const auditCtors2d = [PointQuadtree, PRQuadtree, LinearQuadtree];

test("BUG: quadtree range uses an absolute 1e-9 slack, returning points outside the closed ball", () => {
  for (const Ctor of auditCtors2d) {
    const tree = new Ctor<string>({ dimensions: 2, bounds: { min: [0, 0], max: [1, 1] } });
    tree.insert([0.5, 0.5], "center");
    tree.insert([0.5, 0.5 + 5e-10], "near");
    assert.deepEqual(tree.range([0.5, 0.5], 0).map((r) => r.value), ["center"], `${Ctor.name}: radius 0 must only match the query point`);
    const micro = new Ctor<string>({ dimensions: 2, bounds: { min: [0, 0], max: [1e-6, 1e-6] } });
    micro.insert([0, 0], "a");
    micro.insert([5e-10, 0], "b"); // 500x the radius
    assert.deepEqual(micro.range([0, 0], 1e-12).map((r) => r.value), ["a"], `${Ctor.name}: micro scale`);
  }
  const octree = new Octree<string>({ dimensions: 3, bounds: { min: [0, 0, 0], max: [1, 1, 1] } });
  octree.insert([0.5, 0.5, 0.5], "center");
  octree.insert([0.5, 0.5, 0.5 + 5e-10], "near");
  assert.deepEqual(octree.range([0.5, 0.5, 0.5], 0).map((r) => r.value), ["center"]);
});

test("BUG: Math.hypot breaks quadtree insertion-order ties between equal integer distances", () => {
  // |(2,9)| = |(6,7)| = sqrt(85) exactly; Math.hypot rounds them to different doubles.
  for (const Ctor of auditCtors2d) {
    const tree = new Ctor<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
    tree.insert([2, 9], "first");
    tree.insert([6, 7], "second");
    assert.deepEqual(tree.nearest([0, 0], 2).map((r) => r.value), ["first", "second"], `${Ctor.name}: equal distances must keep insertion order`);
    const [a, b] = tree.nearest([0, 0], 2);
    assert.equal(a?.distance, b?.distance, `${Ctor.name}: equal distances must be reported equal`);
  }
});

/* ---- Phase 6 re-audit round 3 (2026-12-01): failing tests for bugs found after the second fix round ---- */

test("BUG: pruning squares box distances that overflow for huge finite coordinates", () => {
  for (const Ctor of [PRQuadtree, LinearQuadtree]) {
    const tree = new Ctor<string>({ dimensions: 2, bounds: { min: [0, 0], max: [1e300, 1e300] }, leafCapacity: 1 });
    tree.insert([9e299, 1e299], "far"); // ~1.204e300 from the query
    tree.insert([1e299, 1e299], "near"); // ~8.062e299 from the query
    assert.deepEqual(tree.nearest([0, 9e299], 1).map((r) => r.value), ["near"], `${Ctor.name}: nearest`);
    assert.deepEqual(tree.range([0, 9e299], 8.1e299).map((r) => r.value), ["near"], `${Ctor.name}: range`);
  }
  for (const Ctor of [PointQuadtree, Octree]) {
    const dimensions = Ctor === Octree ? 3 : 2;
    let state = 7;
    const random = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 0x1_0000_0000; };
    const tree = new Ctor<number>({ dimensions, bounds: { min: new Array(dimensions).fill(0), max: new Array(dimensions).fill(1e300) }, leafCapacity: 1 });
    for (let index = 0; index < 30; index++) tree.insert(Array.from({ length: dimensions }, () => random() * 1e300), index);
    const query = Array.from({ length: dimensions }, () => random() * 1e300);
    const all = tree.nearest(query, 30); // k = n visits everything
    const radius = (all[5] as { distance: number }).distance;
    assert.deepEqual(tree.nearest(query, 3), all.slice(0, 3), `${Ctor.name}: nearest`);
    assert.deepEqual(tree.range(query, radius), all.filter((r) => r.distance <= radius), `${Ctor.name}: range`);
  }
});

test("BUG: 3-D distance is not permutation-invariant, so equal distances lose insertion order", () => {
  const tree = new Octree<string>({ dimensions: 3, bounds: { min: [0, 0, 0], max: [2, 2, 2] } });
  tree.insert([0.1, 0.1, 1.7], "first");
  tree.insert([0.1, 1.7, 0.1], "second"); // same multiset of coordinate differences
  const [a, b] = tree.nearest([0, 0, 0], 2);
  assert.equal(a?.distance, b?.distance, "equal distances must be reported equal");
  assert.deepEqual([a?.value, b?.value], ["first", "second"]);
});

test("BUG: compactEntries runs an O(n) filter every 32 deletes, so delete is amortized O(n)", () => {
  // White-box: a geometric policy (compact once tombstones exceed the live size) would not compact here.
  const tree = new PRQuadtree<number>({ dimensions: 2, bounds: { min: [0, 0], max: [1000, 1000] } });
  for (let index = 0; index < 10_000; index++) tree.insert([index % 1000, Math.floor(index / 10)], index);
  const view = tree as unknown as { entries: unknown[] };
  let compactions = 0;
  let current = view.entries;
  for (let index = 0; index < 320; index++) {
    tree.delete([index % 1000, Math.floor(index / 10)], index);
    if (view.entries !== current) { compactions++; current = view.entries; }
  }
  assert.ok(compactions <= 1, `${compactions} full-list compactions for 320 deletes at n = 10000`);
});

/* ---- Phase 6 re-audit round 4 (2026-12-02): failing tests for bugs found after the third fix round ---- */

test("BUG: pruneTolerance's absolute 1e-9 floor disables pruning in small universes", () => {
  // Same point set scaled by 1 and by 1e-12: a scale-invariant index evaluates the same
  // number of point distances. White-box spy on the protected `distance` hook.
  for (const Ctor of [PRQuadtree, PointQuadtree, LinearQuadtree, Octree]) {
    const dimensions = Ctor === Octree ? 3 : 2;
    const calls: number[] = [];
    for (const scale of [1, 1e-12]) {
      const tree = new Ctor<number>({
        dimensions,
        bounds: { min: new Array(dimensions).fill(0), max: new Array(dimensions).fill(scale) },
        leafCapacity: 4,
      });
      let state = 11;
      const random = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 0x1_0000_0000; };
      for (let index = 0; index < 2_000; index++) {
        tree.insert(Array.from({ length: dimensions }, () => random() * scale), index);
      }
      const spy = tree as unknown as { distance(a: number[], b: number[]): number };
      const original = spy.distance.bind(tree);
      let count = 0;
      spy.distance = (a, b) => { count++; return original(a, b); };
      const query = new Array(dimensions).fill(0.5 * scale);
      tree.nearest(query, 1);
      tree.range(query, 0.01 * scale);
      calls.push(count);
    }
    const [normal, tiny] = calls as [number, number];
    assert.ok(tiny <= 2 * normal + 16, `${Ctor.name}: ${tiny} distance calls at 1e-12 vs ${normal} at 1`);
  }
});

/* ---- Round 5 regressions: scale invariance, point-quadtree pivot deletion, non-mutating validate ---- */

test("quadtrees match a linear scan in huge, tiny, and subnormal universes", () => {
  const scales = [1e300, 1e-12, 1e-300, 1e-310];
  for (const scale of scales) {
    for (const variant of variants) {
      const dimensions = variant.dimensions;
      let state = 0x18_5000 + dimensions;
      const random = (): number => {
        state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
        return state / 0x1_0000_0000;
      };
      const point = (): number[] =>
        Array.from({ length: dimensions }, () => random() * scale);
      const index = variant.create({
        bounds: {
          min: new Array<number>(dimensions).fill(0),
          max: new Array<number>(dimensions).fill(scale),
        },
        leafCapacity: 2,
        maxDepth: 10,
      });
      const live: Array<{ point: number[]; value: string; seq: number }> = [];
      for (let step = 0; step < 120; step++) {
        if (live.length > 4 && random() < 0.3) {
          const victim = live.splice(Math.floor(random() * live.length), 1)[0]!;
          assert.equal(index.delete(victim.point, victim.value), true);
        } else {
          const entry = { point: point(), value: `v${step}`, seq: step };
          index.insert(entry.point, entry.value);
          live.push(entry);
        }
      }
      const label = `${variant.name} at scale ${scale}`;
      assert.equal(index.validate(), true, `${label}: validate`);
      for (let query = 0; query < 8; query++) {
        const target = point();
        const expected = live
          .map((entry) => ({
            value: entry.value,
            distance: euclideanDistance(target, entry.point),
            seq: entry.seq,
          }))
          .sort((a, b) => a.distance - b.distance || a.seq - b.seq)
          .map(({ value, distance }) => ({ value, distance }));
        assert.deepEqual(index.nearest(target, 3), expected.slice(0, 3), `${label}: nearest`);
        const radius = (expected[5] as { distance: number }).distance;
        assert.deepEqual(
          index.range(target, radius),
          expected.filter((result) => result.distance <= radius),
          `${label}: range`,
        );
      }
    }
  }
});

test("point quadtree pivot deletion keeps the tree in place and bounds ghost pivots", () => {
  const tree = new PointQuadtree<number>({
    dimensions: 2,
    bounds: { min: [0, 0], max: [1000, 1000] },
  });
  let state = 0x18_6000;
  const random = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
  const points: number[][] = [];
  for (let index = 0; index < 2_000; index++) {
    const point = [random() * 1000, random() * 1000];
    points.push(point);
    tree.insert(point, index);
  }
  const internals = tree as unknown as {
    root: { entry: { active: boolean } } | null;
    ghosts: { count: number };
  };
  const rootBefore = internals.root;
  // The first insertion is the root pivot; deleting it must not rebuild the whole tree.
  assert.equal(tree.delete(points[0] as number[], 0), true);
  assert.equal(internals.root, rootBefore, "root node is reused, not rebuilt");
  assert.equal(internals.root?.entry.active, false, "root pivot stays as a routing ghost");
  assert.deepEqual(tree.search({ min: points[0] as number[], max: points[0] as number[] }), []);
  // An equal insert revives the ghost pivot in place.
  tree.insert(points[0] as number[], -1);
  assert.equal(internals.root, rootBefore);
  assert.equal(internals.root?.entry.active, true);
  assert.equal(internals.ghosts.count, 0);
  assert.equal(tree.validate(), true);

  for (let index = 1; index < 1_950; index++) {
    assert.equal(tree.delete(points[index] as number[], index), true);
    assert.ok(
      internals.ghosts.count <= Math.max(32, tree.size),
      `ghosts ${internals.ghosts.count} exceed max(32, size ${tree.size})`,
    );
    if (index % 150 === 0) {
      assert.equal(tree.validate(), true, `validate after ${index} deletes`);
    }
  }
  assert.deepEqual(tree.toArray(), [...Array.from({ length: 50 }, (_v, k) => 1_950 + k), -1]);
  assert.equal(tree.validate(), true);
  assert.deepEqual(
    tree.nearest(points[1_999] as number[], 1).map((result) => result.value),
    [1_999],
  );
});

test("linear quadtree validate does not refresh its cached code order", () => {
  const tree = new LinearQuadtree<string>({
    dimensions: 2,
    bounds: { min: [0, 0], max: [16, 16] },
  });
  tree.insert([1, 1], "a");
  tree.insert([9, 9], "b");
  const internals = tree as unknown as { codesDirty: boolean };
  assert.equal(internals.codesDirty, true);
  assert.equal(tree.validate(), true);
  assert.equal(internals.codesDirty, true, "validate must not mutate the cache");
  const codes = tree.codesInOrder();
  assert.deepEqual(codes, [...codes].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)));
  assert.equal(internals.codesDirty, false);
});

/* ---- Phase 6 Part 18 audit (2026-12-08) ---- */

test("BUG: bucket quadtree midpoint overflows in a huge offset universe, degenerating the tree", () => {
  const low = 1e308;
  const step = 0.08e308;
  for (const make of [
    () => new PRQuadtree<number>({ dimensions: 2, bounds: { min: [low, low], max: [1.7e308, 1.7e308] }, leafCapacity: 1 }),
    () => new Octree<number>({ dimensions: 3, bounds: { min: [low, low, low], max: [1.7e308, 1.7e308, 1.7e308] }, leafCapacity: 1 }),
  ]) {
    const tree = make();
    const dims = tree.bounds.min.length;
    for (let i = 0; i < 64; i++) {
      const point = [low + (i % 8) * step, low + Math.floor(i / 8) * step];
      if (dims === 3) point.push(low);
      tree.insert(point, i);
    }
    assert.equal(tree.validate(), true);
    assert.ok(tree.depth <= 4, `${tree.constructor.name}: 64 grid points need depth 3, got ${tree.depth}`);
    const finite = (node: { bounds: Bounds; children: unknown[] | null }): boolean =>
      [...node.bounds.min, ...node.bounds.max].every(Number.isFinite) &&
      (node.children ?? []).every((child) => finite(child as typeof node));
    assert.ok(finite((tree as unknown as { root: { bounds: Bounds; children: unknown[] | null } }).root), "cell corners stay finite");
  }
});

test("BUG: LinearQuadtree nearest scans every bucket when cells arrive far-to-near (O(c*b), not O(c + b))", () => {
  const bucket = 64;
  const tree = new LinearQuadtree<number>({ dimensions: 2, bounds: { min: [0, 0], max: [1024, 1024] }, maxDepth: 6 });
  const cells: number[][] = [];
  for (let row = 0; row < 16; row++) for (let col = 0; col < 64; col++) cells.push([col, row]);
  cells.sort((a, b) => (b[0] as number) ** 2 + (b[1] as number) ** 2 - ((a[0] as number) ** 2 + (a[1] as number) ** 2));
  let id = 0;
  for (const [col, row] of cells) {
    for (let j = 0; j < bucket; j++) tree.insert([(col as number) * 16 + 1 + (j % 8), (row as number) * 16 + 1 + Math.floor(j / 8)], id++);
  }
  const internals = tree as unknown as { distance(a: Point, b: Point): number };
  const original = internals.distance;
  let evaluations = 0;
  internals.distance = function (this: unknown, a: Point, b: Point): number {
    evaluations++;
    return original.call(this, a, b);
  };
  const result = tree.nearest([0, 0], 1);
  assert.equal(result[0]?.distance, Math.SQRT2);
  assert.ok(evaluations <= 8 * bucket, `nearest evaluated ${evaluations} points for c=${cells.length}, b=${bucket}`);
});

test("BUG: validate misses an entry moved into the sibling cell across a split plane", () => {
  const tree = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] }, leafCapacity: 4 });
  for (const [point, value] of [[[1, 1], "a"], [[8, 2], "b"], [[12, 12], "c"], [[13, 13], "d"], [[14, 14], "e"]] as const) {
    tree.insert(point, value);
  }
  const root = (tree as unknown as { root: { children: Array<{ entries: unknown[] }> } }).root;
  const moved = root.children[1]?.entries.pop();
  root.children[0]?.entries.push(moved);
  assert.notEqual(tree.validate(), true, "[8, 2] routes to the high-x child, not the low one");

  const point = new PointQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] }, maxDepth: 1 });
  point.insert([8, 8], "root");
  point.insert([2, 2], "low");
  point.insert([10, 3], "high");
  point.insert([8, 3], "plane"); // overflow of the high-x child at maxDepth
  const children = (point as unknown as { root: { children: Array<{ overflow: unknown[] }> } }).root.children;
  const entry = children[1]?.overflow.pop();
  children[0]?.overflow.push(entry);
  assert.notEqual(point.validate(), true, "[8, 3] routes to the high-x child of the root pivot");
});

test("BUG: validate misses a corrupted node depth", () => {
  const tree = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] }, leafCapacity: 1 });
  tree.insert([1, 1], "a");
  tree.insert([12, 12], "b");
  (tree as unknown as { root: { children: Array<{ depth: number }> } }).root.children[0]!.depth = 5;
  assert.notEqual(tree.validate(), true);
  const point = new PointQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  point.insert([8, 8], "a");
  point.insert([1, 1], "b");
  (point as unknown as { root: { children: Array<{ depth: number } | null> } }).root.children[0]!.depth = 7;
  assert.notEqual(point.validate(), true);
});

test("BUG: validate misses a stored entry replaced by a second copy of another entry", () => {
  const tree = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  tree.insert([1, 1], "a");
  tree.insert([2, 2], "b");
  const leaf = (tree as unknown as { root: { entries: unknown[] } }).root;
  leaf.entries[1] = leaf.entries[0];
  assert.notEqual(tree.validate(), true, "entry 'b' is no longer reachable");
  const point = new PointQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  point.insert([1, 1], "a");
  point.insert([1, 1], "b");
  const node = (point as unknown as { root: { entry: unknown; duplicates: unknown[] } }).root;
  node.duplicates[0] = node.entry;
  assert.notEqual(point.validate(), true);
});

test("BUG: validate misses a root cell that differs from the universe and an uncollapsed subdivision", () => {
  const tree = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  tree.insert([1, 1], "a");
  const internals = tree as unknown as { root: { bounds: Bounds } };
  internals.root.bounds = { min: [0, 0], max: [100, 100] };
  assert.notEqual(tree.validate(), true, "root cell must equal the universe");

  const point = new PointQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  point.insert([1, 1], "a");
  (point as unknown as { root: { bounds: Bounds } }).root.bounds = { min: [-5, -5], max: [16, 16] };
  assert.notEqual(point.validate(), true, "point quadtree root cell must equal the universe");

  // One live point below an internal node: deletions must have merged it back into one leaf.
  const pr = new PRQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] }, leafCapacity: 1 });
  pr.insert([1, 1], "a");
  pr.insert([12, 12], "b");
  type Node = { entries: unknown[]; children: Node[] | null };
  const prRoot = (pr as unknown as { root: Node }).root;
  const split = prRoot.children as Node[];
  assert.equal(pr.delete([12, 12]), true);
  assert.equal(prRoot.children, null, "a single live point collapses to one leaf");
  prRoot.children = split; // re-attach the stale subdivision with the live entry inside it
  split[0]!.entries = prRoot.entries;
  split[3]!.entries = [];
  prRoot.entries = [];
  assert.notEqual(pr.validate(), true, "an internal node holding <= leafCapacity points must have been merged");
});

test("BUG: LinearQuadtree validate misses a cell entry replaced by a second copy of another entry", () => {
  const tree = new LinearQuadtree<string>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  tree.insert([1, 1], "a");
  tree.insert([1, 1], "b");
  const cells = (tree as unknown as { cells: Map<bigint, { entries: unknown[] }> }).cells;
  const cell = [...cells.values()][0]!;
  cell.entries[1] = cell.entries[0];
  assert.notEqual(tree.validate(), true);
});

/* ---- Phase 6 fix (2026-12-09): RegionQuadtree removed as a duplicate of PRQuadtree ---- */

test("RegionQuadtree is no longer exported; PRQuadtree is the single bucket quadtree", async () => {
  const library = (await import("../../src/index.ts")) as Record<string, unknown>;
  const quadtrees = (await import("../../src/quadtrees/index.ts")) as Record<string, unknown>;
  assert.equal(library["RegionQuadtree"], undefined);
  assert.equal(quadtrees["RegionQuadtree"], undefined);
  assert.equal(typeof quadtrees["PRQuadtree"], "function");
});

test("PRQuadtree.deserialize accepts a legacy RegionQuadtree payload and re-serializes as PRQuadtree", () => {
  const legacy = {
    type: "RegionQuadtree",
    version: 1,
    dimensions: 2,
    bounds: { min: [0, 0], max: [16, 16] },
    maxDepth: 16,
    leafCapacity: 4,
    entries: [[[2, 3], "a"], [[10, 10], "b"], [[2, 3], "c"]],
  };
  for (const input of [legacy, JSON.stringify(legacy)]) {
    const tree = PRQuadtree.deserialize<string>(input);
    assert.ok(tree instanceof PRQuadtree);
    assert.equal(tree.validate(), true);
    assert.deepEqual(tree.toArray(), ["a", "b", "c"]);
    assert.equal(tree.leafCapacity, 4);
    assert.deepEqual(tree.search({ min: [0, 0], max: [4, 4] }), ["a", "c"]);
    const record = JSON.parse(tree.serialize()) as { type: string };
    assert.equal(record.type, "PRQuadtree");
  }
  // Other quadtree tags are still rejected, and the legacy tag is only accepted by PRQuadtree.
  assert.throws(() => PRQuadtree.deserialize({ ...legacy, type: "PointQuadtree" }), TypeError);
  assert.throws(() => PointQuadtree.deserialize(legacy), TypeError);
  assert.throws(() => LinearQuadtree.deserialize(legacy), TypeError);
});

test("PRQuadtree with the former RegionQuadtree configuration (default leafCapacity 4) merges after deletes", () => {
  const tree = new PRQuadtree<number>({ dimensions: 2, bounds: { min: [0, 0], max: [16, 16] } });
  assert.equal(tree.leafCapacity, 4);
  for (let index = 0; index < 40; index++) tree.insert([(index * 5) % 16, (index * 3) % 16], index);
  assert.ok(tree.depth > 0);
  for (let index = 0; index < 37; index++) assert.equal(tree.delete([(index * 5) % 16, (index * 3) % 16], index), true);
  assert.equal(tree.validate(), true);
  assert.equal(tree.depth, 0, "three live points under capacity 4 must collapse to one leaf");
});
