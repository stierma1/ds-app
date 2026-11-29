import test from "node:test";
import assert from "node:assert/strict";

import {
  BallTree,
  BKTree,
  BurkhardKellerTree,
  CoverTree,
  KdTree,
  MetricTree,
  RangeTreeD,
  SpatialHash,
  VantagePointTree,
  euclideanDistance,
} from "../../src/index.ts";
import type { Point, PointIndex, PointIndexOptions } from "../../src/index.ts";

interface SpatialVariant {
  readonly name: string;
  readonly type: string;
  create(dimensions?: number): PointIndex<string>;
  deserialize(json: unknown): PointIndex<string>;
}

const variants: SpatialVariant[] = [
  {
    name: "KdTree",
    type: "KdTree",
    create: (dimensions = 2) => new KdTree<string>({ dimensions }),
    deserialize: (json) => KdTree.deserialize<string>(json),
  },
  {
    name: "BallTree",
    type: "BallTree",
    create: (dimensions = 2) => new BallTree<string>({ dimensions }),
    deserialize: (json) => BallTree.deserialize<string>(json),
  },
  {
    name: "CoverTree",
    type: "CoverTree",
    create: (dimensions = 2) => new CoverTree<string>({ dimensions }),
    deserialize: (json) => CoverTree.deserialize<string>(json),
  },
  {
    name: "SpatialHash",
    type: "SpatialHash",
    create: (dimensions = 2) => new SpatialHash<string>({ dimensions }),
    deserialize: (json) => SpatialHash.deserialize<string>(json),
  },
  {
    name: "RangeTreeD",
    type: "RangeTreeD",
    create: (dimensions = 2) => new RangeTreeD<string>({ dimensions }),
    deserialize: (json) => RangeTreeD.deserialize<string>(json),
  },
  {
    name: "VantagePointTree",
    type: "VantagePointTree",
    create: (dimensions = 2) =>
      new VantagePointTree<string>({ dimensions }),
    deserialize: (json) => VantagePointTree.deserialize<string>(json),
  },
  {
    name: "MetricTree",
    type: "MetricTree",
    create: (dimensions = 2) => new MetricTree<string>({ dimensions }),
    deserialize: (json) => MetricTree.deserialize<string>(json),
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
    return state / 0x100000000;
  };
}

function activeEntries(model: readonly ModelEntry[]): ModelEntry[] {
  return model.filter((entry) => entry.active);
}

function sortedByDistance(
  entries: readonly ModelEntry[],
  point: Point,
  metric: (a: Point, b: Point) => number = euclideanDistance,
): Array<{ value: string; distance: number; seq: number }> {
  return entries
    .map((entry) => ({
      value: entry.value,
      distance: metric(point, entry.point),
      seq: entry.seq,
    }))
    .sort((a, b) => a.distance - b.distance || a.seq - b.seq);
}

function inBox(point: Point, min: Point, max: Point): boolean {
  for (let index = 0; index < point.length; index++) {
    if (
      (point[index] as number) < (min[index] as number) ||
      (point[index] as number) > (max[index] as number)
    ) {
      return false;
    }
  }
  return true;
}

function assertQueryParity(
  index: PointIndex<string>,
  model: readonly ModelEntry[],
  label: string,
  metric: (a: Point, b: Point) => number = euclideanDistance,
): void {
  const live = activeEntries(model);
  assert.equal(index.size, live.length, `${label}: size`);
  assert.deepEqual(
    index.toArray(),
    live.map((entry) => entry.value),
    `${label}: toArray`,
  );

  const dimensions = live[0]?.point.length ?? 2;
  const boxes =
    dimensions === 2
      ? [
          { min: [0, 0], max: [5, 5] },
          { min: [2, 1], max: [7, 6] },
          { min: [9, 9], max: [10, 10] },
        ]
      : [
          { min: [0, 0, 0], max: [5, 5, 5] },
          { min: [1, 1, 1], max: [2, 2, 4] },
        ];
  for (const box of boxes) {
    assert.deepEqual(
      index.search(box),
      live
        .filter((entry) => inBox(entry.point, box.min, box.max))
        .map((entry) => entry.value),
      `${label}: search(${JSON.stringify(box)})`,
    );
  }

  const queries =
    dimensions === 2
      ? [
          [0, 0],
          [3, 3],
          [5, 5],
        ]
      : [
          [1, 1, 1],
          [5, 5, 5],
        ];
  for (const query of queries) {
    const expected = sortedByDistance(live, query, metric);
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
    const radius = 2.5;
    assert.deepEqual(
      index.range(query, radius),
      expected
        .filter((candidate) => candidate.distance <= radius)
        .map(({ value, distance }) => ({ value, distance })),
      `${label}: range(${JSON.stringify(query)}, ${radius})`,
    );
  }
  assert.equal(index.validate(), true, `${label}: validate`);
}

test("spatial indexes share the point-index contract", () => {
  for (const variant of variants) {
    const index = variant.create();
    assert.equal(index.size, 0, `${variant.name}: empty size`);
    assert.equal(index.isEmpty(), true, `${variant.name}: empty`);
    assert.equal(index.validate(), true, `${variant.name}: empty validate`);
    assert.deepEqual(index.toArray(), [], `${variant.name}: empty array`);
    assert.deepEqual(index.nearest([0, 0]), [], `${variant.name}: empty nn`);
    assert.deepEqual(index.range([0, 0], 1), [], `${variant.name}: empty range`);

    const points: Point[] = [
      [1, 2],
      [4, 5],
      [2, 8],
      [7, 1],
      [3, 3],
      [1, 2],
    ];
    points.forEach((point, position) => {
      index.insert(point, `v${position}`);
    });
    assert.equal(index.size, points.length, `${variant.name}: size after insert`);
    assert.deepEqual(
      index.toArray(),
      points.map((_, position) => `v${position}`),
      `${variant.name}: insertion order`,
    );
    assert.deepEqual(
      [...index],
      points.map((_, position) => `v${position}`),
      `${variant.name}: iterator`,
    );
    assert.deepEqual(
      index.search({ min: [0, 0], max: [3, 3] }),
      ["v0", "v4", "v5"],
      `${variant.name}: box search`,
    );

    const nearest = index.nearest([3, 4], 3);
    assert.deepEqual(
      nearest.map((result) => result.value),
      ["v4", "v1", "v0"],
      `${variant.name}: nearest order`,
    );
    assert.equal(nearest[0]?.distance, 1, `${variant.name}: nearest distance`);

    const duplicateTies = index.nearest([1, 2], 2);
    assert.deepEqual(
      duplicateTies.map((result) => result.value),
      ["v0", "v5"],
      `${variant.name}: duplicate tie order`,
    );

    assert.equal(index.delete([1, 2], "does-not-exist"), false);
    assert.equal(index.delete([1, 2], "v0"), true);
    assert.equal(index.delete([1, 2]), true);
    assert.equal(index.delete([1, 2]), false);
    assert.equal(index.size, 4, `${variant.name}: size after deletes`);
    assert.deepEqual(
      index.nearest([1, 2], 2).map((result) => result.value),
      ["v4", "v1"],
      `${variant.name}: nearest after deletes`,
    );
    assert.equal(index.validate(), true, `${variant.name}: validate after delete`);

    const json = index.serialize();
    const record = JSON.parse(json) as { type?: unknown; version?: unknown };
    assert.equal(record.type, variant.type, `${variant.name}: serialized type`);
    assert.equal(record.version, 1, `${variant.name}: serialized version`);
    const restored = variant.deserialize(json);
    assert.equal(restored.size, index.size, `${variant.name}: restored size`);
    assert.deepEqual(restored.toArray(), index.toArray(), `${variant.name}: restored values`);
    assert.equal(restored.validate(), true, `${variant.name}: restored validate`);

    index.clear();
    assert.equal(index.size, 0, `${variant.name}: clear`);
    assert.deepEqual(index.toArray(), [], `${variant.name}: cleared array`);
    assert.equal(index.validate(), true, `${variant.name}: cleared validate`);
  }
});

test("spatial indexes validate dimensions, arguments, and malformed input", () => {
  assert.throws(() => new KdTree<string>({} as PointIndexOptions), TypeError);
  assert.throws(
    () => new KdTree<string>({ dimensions: 0 }),
    RangeError,
  );
  assert.throws(
    () => new KdTree<string>({ dimensions: 1.5 }),
    TypeError,
  );
  assert.throws(
    () => new MetricTree<string>({ dimensions: 2, metric: 1 as never }),
    TypeError,
  );

  for (const variant of variants) {
    const index = variant.create(2);
    assert.throws(() => index.insert([1] as Point, "short"), RangeError);
    assert.throws(() => index.insert([1, 2, 3] as Point, "long"), RangeError);
    assert.throws(
      () => index.insert([Number.NaN, 2] as Point, "nan"),
      TypeError,
    );
    assert.throws(
      () => index.insert([1, 2] as Point, undefined as never),
      TypeError,
    );
    index.insert([1, 2], "a");
    assert.throws(() => index.search({ min: [0], max: [1, 1] }), RangeError);
    assert.throws(
      () => index.search({ min: [3, 0], max: [1, 1] }),
      RangeError,
    );
    assert.throws(() => index.nearest([1, 2], 1.5), TypeError);
    assert.throws(() => index.nearest([1, 2], -1), RangeError);
    assert.throws(() => index.range([1, 2], -1), RangeError);
    assert.throws(
      () => index.range([1, 2], Number.POSITIVE_INFINITY),
      TypeError,
    );
    assert.deepEqual(index.nearest([1, 2], 0), [], `${variant.name}: k=0`);
    assert.equal(index.validate(), true, `${variant.name}: still valid`);

    assert.throws(() => variant.deserialize("{"), TypeError);
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({ type: variant.type, version: 9, dimensions: 2, entries: [] }),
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
            cellSize: 1,
            entries: [[[1], "a"]],
          }),
        ),
      RangeError,
    );
  }
});

test("spatial indexes match a linear model over randomized operations", () => {
  const steps = 400;
  const random = seeded(0x5a7a1);
  for (const variant of variants) {
    const index = variant.create(2);
    const model: ModelEntry[] = [];
    for (let step = 0; step < steps; step++) {
      const point = [
        Math.floor(random() * 10),
        Math.floor(random() * 10),
      ];
      const choice = random();
      if (choice < 0.5) {
        const value = `v${step}`;
        index.insert(point, value);
        model.push({
          point: [...point],
          value,
          seq: step,
          active: true,
        });
      } else if (choice < 0.72) {
        const live = activeEntries(model);
        let pointToDelete = point;
        let valueToDelete: string | undefined;
        if (live.length > 0 && random() < 0.8) {
          const target = live[
            Math.floor(random() * live.length)
          ] as ModelEntry;
          pointToDelete = target.point;
          if (random() < 0.5) {
            valueToDelete = target.value;
          }
        }
        const victim = model.find(
          (entry) =>
            entry.active &&
            entry.point.every(
              (coordinate, index) => coordinate === pointToDelete[index],
            ) &&
            (valueToDelete === undefined || entry.value === valueToDelete),
        );
        if (victim !== undefined) {
          victim.active = false;
        }
        assert.equal(
          index.delete(pointToDelete, valueToDelete),
          victim !== undefined,
          `step ${step}: ${variant.name} delete`,
        );
      }
      if (step % 20 === 0) {
        assertQueryParity(index, model, `${variant.name} step ${step}`);
      } else {
        assert.equal(index.validate(), true, `${variant.name} step ${step}: validate`);
      }
    }
    assertQueryParity(index, model, `${variant.name} final`);
  }
});

test("spatial indexes support 3D points and non-Euclidean metrics", () => {
  const manhattan = (a: Point, b: Point): number => {
    let sum = 0;
    for (let index = 0; index < a.length; index++) {
      sum += Math.abs((a[index] as number) - (b[index] as number));
    }
    return sum;
  };
  const metricVariants = [
    {
      name: "VantagePointTree",
      create: () =>
        new VantagePointTree<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        VantagePointTree.deserialize<string>(json, {
          dimensions: 3,
          metric: manhattan,
        }),
    },
    {
      name: "MetricTree",
      create: () =>
        new MetricTree<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        MetricTree.deserialize<string>(json, {
          dimensions: 3,
          metric: manhattan,
        }),
    },
    {
      name: "KdTree",
      create: () => new KdTree<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        KdTree.deserialize<string>(json, { dimensions: 3, metric: manhattan }),
    },
    {
      name: "BallTree",
      create: () => new BallTree<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        BallTree.deserialize<string>(json, { dimensions: 3, metric: manhattan }),
    },
    {
      name: "CoverTree",
      create: () => new CoverTree<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        CoverTree.deserialize<string>(json, { dimensions: 3, metric: manhattan }),
    },
    {
      name: "SpatialHash",
      create: () =>
        new SpatialHash<string>({ dimensions: 3, metric: manhattan }),
      deserialize: (json: unknown) =>
        SpatialHash.deserialize<string>(json, {
          dimensions: 3,
          metric: manhattan,
        }),
    },
  ];
  const points: Point[] = [
    [1, 2, 3],
    [2, 2, 3],
    [5, 5, 5],
    [0, 0, 0],
    [1, 2, 4],
  ];
  for (const variant of metricVariants) {
    const index = variant.create();
    points.forEach((point, position) => index.insert(point, `v${position}`));
    assertQueryParity(index, points.map((point, seq) => ({
      point: [...point],
      value: `v${seq}`,
      seq,
      active: true,
    })), `${variant.name} 3D`, manhattan);
    const restored = variant.deserialize(index.serialize());
    assert.deepEqual(
      restored.nearest([1, 1, 1], 3),
      index.nearest([1, 1, 1], 3),
      `${variant.name}: metric survives deserialization via options`,
    );
  }
});

test("RangeTreeD exposes the d-dimensional orthogonal range form", () => {
  const tree = new RangeTreeD<string>({ dimensions: 3 });
  tree.build([
    [[1, 2, 3], "a"],
    [[4, 5, 6], "b"],
    [[2, 2, 2], "c"],
    [[9, 9, 9], "d"],
  ]);
  assert.deepEqual(tree.range([0, 0, 0], [3, 3, 3]), ["a", "c"]);
  assert.deepEqual(tree.orthogonalRange([0, 0, 0], [3, 3, 3]), ["a", "c"]);
  assert.deepEqual(tree.search({ min: [0, 0, 0], max: [3, 3, 3] }), ["a", "c"]);
  assert.deepEqual(
    tree.range([1, 1, 1], 2).map((result) => result.value),
    ["c"],
  );
});

test("ball and cover trees handle bucket leaves, duplicates, and leaf sizes", () => {
  const points: Point[] = [
    [0, 0],
    [0, 0],
    [1, 0],
    [2, 0],
    [10, 10],
    [11, 10],
    [12, 10],
  ];
  const model: ModelEntry[] = points.map((point, seq) => ({
    point: [...point],
    value: `v${seq}`,
    seq,
    active: true,
  }));
  const variants = [
    new BallTree<string>({ dimensions: 2, leafSize: 3 }),
    new CoverTree<string>({ dimensions: 2 }),
  ];
  for (const index of variants) {
    points.forEach((point, seq) => index.insert(point, `v${seq}`));
    assertQueryParity(index, model, index.constructor.name);
    assert.equal(index.leafSize, index instanceof BallTree ? 3 : 1);
    assert.deepEqual(
      index.nearest([0, 0], 2).map((result) => result.value),
      ["v0", "v1"],
      `${index.constructor.name}: duplicate bucket order`,
    );
  }
});

test("spatial hash indexes cells, boundaries, and serializes its cell size", () => {
  const hash = new SpatialHash<string>({ dimensions: 2, cellSize: 2 });
  hash.insert([-1, -1], "a");
  hash.insert([0, 0], "b");
  hash.insert([1.9, 1.9], "c");
  hash.insert([2, 2], "d");
  hash.insert([-2.1, 3.5], "e");
  assert.equal(hash.cellSize, 2);
  assert.deepEqual(hash.search({ min: [-1, -1], max: [2, 2] }), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.deepEqual(hash.search({ min: [2, 2], max: [2, 2] }), ["d"]);
  assert.deepEqual(
    hash.range([0, 0], 3).map((result) => result.value),
    ["b", "a", "c", "d"],
  );
  assert.deepEqual(
    hash.nearest([10, 10], 2).map((result) => result.value),
    ["d", "c"],
  );
  assert.equal(hash.validate(), true);

  const json = hash.serialize();
  const record = JSON.parse(json) as { cellSize?: unknown; type?: unknown };
  assert.equal(record.type, "SpatialHash");
  assert.equal(record.cellSize, 2);
  const restored = SpatialHash.deserialize<string>(json);
  assert.equal(restored.cellSize, 2);
  assert.deepEqual(restored.toArray(), hash.toArray());
  assert.deepEqual(restored.search({ min: [-1, -1], max: [2, 2] }), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.throws(
    () => SpatialHash.deserialize<string>(json, { dimensions: 2, cellSize: 3 }),
    TypeError,
  );
  assert.throws(
    () => new SpatialHash<string>({ dimensions: 2, cellSize: 0 }),
    RangeError,
  );
  assert.throws(
    () => new SpatialHash<string>({ dimensions: 2, cellSize: Number.NaN }),
    TypeError,
  );
});

test("metric-tree aliases share the implementation", () => {
  const a = new BKTree<string>({ dimensions: 2 });
  const b = new BurkhardKellerTree<string>({ dimensions: 2 });
  a.insert([0, 0], "a");
  b.insert([0, 0], "b");
  assert.deepEqual(a.nearest([0, 0], 1), [
    { value: "a", distance: 0 },
  ]);
  assert.deepEqual(b.nearest([0, 0], 1), [
    { value: "b", distance: 0 },
  ]);
});

test("validate detects deliberate structural corruption without mutating", () => {
  const kd = new KdTree<string>({ dimensions: 2 });
  kd.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
  ]);
  const kdRoot = (
    kd as unknown as {
      _root: { left: { entry: { point: number[] } } | null };
    }
  )._root;
  if (kdRoot?.left !== null && kdRoot?.left !== undefined) {
    kdRoot.left.entry.point[0] = 100;
    assert.equal(typeof kd.validate(), "string");
  }

  const range = new RangeTreeD<string>({ dimensions: 2 });
  range.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
  ]);
  const rangeRoot = (
    range as unknown as { _root: { min: number[] } | null }
  )._root;
  if (rangeRoot !== null) {
    rangeRoot.min[0] = -100;
    assert.equal(typeof range.validate(), "string");
  }

  const vantage = new VantagePointTree<string>({ dimensions: 2 });
  vantage.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
  ]);
  const vpRoot = (
    vantage as unknown as { _root: { radius: number } | null }
  )._root;
  if (vpRoot !== null) {
    vpRoot.radius = -1;
    assert.equal(typeof vantage.validate(), "string");
  }

  const metric = new MetricTree<string>({ dimensions: 2 });
  metric.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
  ]);
  const metricRoot = (
    metric as unknown as {
      _root: { children: Map<number, unknown> } | null;
    }
  )._root;
  if (metricRoot !== null) {
    const child = metricRoot.children.values().next().value;
    metricRoot.children.set(999, child);
    assert.equal(typeof metric.validate(), "string");
  }

  const ball = new BallTree<string>({ dimensions: 2 });
  ball.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
  ]);
  const ballRoot = (ball as unknown as { _root: { radius: number } | null })._root;
  if (ballRoot !== null) {
    ballRoot.radius = -1;
    assert.equal(typeof ball.validate(), "string");
  }

  const cover = new CoverTree<string>({ dimensions: 2 });
  cover.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
    [[3, 3], "d"],
  ]);
  const coverRoot = (
    cover as unknown as { _root: { radius: number } | null }
  )._root;
  if (coverRoot !== null) {
    coverRoot.radius = -1;
    assert.equal(typeof cover.validate(), "string");
  }

  const hash = new SpatialHash<string>({ dimensions: 2 });
  hash.build([
    [[0, 0], "a"],
    [[1, 1], "b"],
    [[2, 2], "c"],
  ]);
  const cells = (
    hash as unknown as { _cells: Map<string, unknown[]> }
  )._cells;
  const firstKey = cells.keys().next().value;
  if (typeof firstKey === "string") {
    cells.delete(firstKey);
    assert.equal(typeof hash.validate(), "string");
  }

  const clean = new KdTree<string>({ dimensions: 2 });
  clean.insert([1, 2], "a");
  const before = clean.toArray();
  assert.equal(clean.validate(), true);
  assert.deepEqual(clean.toArray(), before);
});
