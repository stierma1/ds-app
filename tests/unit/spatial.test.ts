import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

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

/* ---- Phase 6 mid-point audit (2026-12-01): failing tests that pin confirmed bugs ---- */

test("BUG: BallTree and CoverTree box search misses a point on the ball boundary (integer coords)", () => {
  // sqrt(18) ** 2 === 17.999999999999996 < 18, so the ball-box prune drops [5, 5].
  const ball = new BallTree<string>({ dimensions: 2, leafSize: 2 });
  ball.build([[[2, 2], "a"], [[5, 5], "b"]]);
  assert.deepEqual(ball.search({ min: [5, 5], max: [5, 5] }), ["b"]);

  const cover = new CoverTree<string>({ dimensions: 2 });
  cover.insert([2, 2], "a");
  cover.insert([5, 5], "b");
  assert.deepEqual(cover.search({ min: [5, 5], max: [5, 5] }), ["b"]);
});

test("BUG: metric range() drops points at exactly the query radius", () => {
  const cases: Array<[string, () => { insert(p: Point, v: string): void; range(p: Point, r: number): unknown[] }, number[], number]> = [
    ["BallTree", () => new BallTree<string>({ dimensions: 1 }), [0.5, 0.2], 0.1],
    ["CoverTree", () => new CoverTree<string>({ dimensions: 1 }), [0.1, 0.3], 0.4],
    ["VantagePointTree", () => new VantagePointTree<string>({ dimensions: 1 }), [0.5, 0.3], 0.1],
    ["MetricTree", () => new MetricTree<string>({ dimensions: 1 }), [0.4, 0.3], 0.1],
    ["SpatialHash", () => new SpatialHash<string>({ dimensions: 1 }), [0.01], 0.04],
  ];
  for (const [name, create, xs, q] of cases) {
    const index = create();
    xs.forEach((x, i) => index.insert([x], `p${i}`));
    for (const x of xs) {
      const radius = euclideanDistance([q], [x]);
      const expected = xs.filter((y) => euclideanDistance([q], [y]) <= radius).length;
      assert.equal(index.range([q], radius).length, expected, `${name}: range([${q}], ${radius})`);
    }
  }
});

test("BUG: nearest() breaks exact distance ties out of insertion order", () => {
  // p1 (0.2) and p3 (0) are both at distance 0.1 from 0.1; p1 was inserted first.
  const ball = new BallTree<string>({ dimensions: 1 });
  ball.build([[[0.4], "p0"], [[0.2], "p1"], [[0.4], "p2"], [[0], "p3"], [[0.1], "p4"]]);
  assert.deepEqual(ball.nearest([0.1], 2).map((r) => r.value), ["p4", "p1"]);

  // p0, p2, p3, p4 are all at distance 0.1 from 0.1; insertion order puts p0, p2 first.
  const cover = new CoverTree<string>({ dimensions: 1 });
  cover.build([[[0], "p0"], [[0.5], "p1"], [[0.2], "p2"], [[0.2], "p3"], [[0], "p4"]]);
  assert.deepEqual(cover.nearest([0.1], 2).map((r) => r.value), ["p0", "p2"]);
});

test("BUG: SpatialHash search/range never terminate when cell indices exceed 2^53", () => {
  // indices[d] + 1 === indices[d] for 1e17, so the cell odometer never advances. Run in a
  // child process so the hang cannot wedge the test runner.
  const script = `
    const { SpatialHash } = await import(${JSON.stringify(new URL("../../src/index.ts", import.meta.url).href)});
    const hash = new SpatialHash({ dimensions: 1 });
    hash.insert([0], "a");
    const box = hash.search({ min: [1e17], max: [1e17] });
    const near = hash.range([1e17], 0);
    console.log(JSON.stringify([box, near]));
  `;
  const result = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
    timeout: 5000,
    encoding: "utf8",
  });
  assert.equal(result.signal, null, "query hung and was killed");
  assert.equal(result.stdout.trim(), "[[],[]]");
});

test("BUG: VantagePointTree and MetricTree overflow the stack on duplicate points", () => {
  const entries = Array.from({ length: 6000 }, (_, i) => [[1, 1], i] as const);
  for (const index of [
    new VantagePointTree<number>({ dimensions: 2 }),
    new MetricTree<number>({ dimensions: 2 }),
  ]) {
    index.build(entries);
    assert.equal(index.nearest([1, 1], 1).length, 1);
    assert.equal(index.range([1, 1], 0).length, 6000);
    assert.equal(index.validate(), true);
  }
});

test("BUG: BallTree incremental insertion of duplicate or collinear points overflows the stack", () => {
  for (const pointFor of [(_: number) => [1, 1], (i: number) => [i, 0]]) {
    const ball = new BallTree<number>({ dimensions: 2 });
    for (let i = 0; i < 6000; i++) {
      ball.insert(pointFor(i), i);
    }
    assert.equal(ball.nearest([0, 0], 1).length, 1);
    assert.equal(ball.validate(), true);
  }
});

test("BUG: KdTree overflows the stack after sorted incremental inserts", () => {
  const kd = new KdTree<number>({ dimensions: 1 });
  for (let i = 0; i < 30000; i++) {
    kd.insert([i], i);
  }
  assert.deepEqual(kd.nearest([30000], 1), [{ value: 29999, distance: 1 }]);
});

test("BUG: Euclidean distance overflows to Infinity for finite points and validate() rejects a valid tree", () => {
  for (const index of [
    new BallTree<string>({ dimensions: 1 }),
    new CoverTree<string>({ dimensions: 1 }),
  ]) {
    index.insert([1e200], "a");
    index.insert([-1e200], "b");
    assert.equal(index.validate(), true);
    assert.deepEqual(index.nearest([-1e200], 2), [
      { value: "b", distance: 0 },
      { value: "a", distance: 2e200 },
    ]);
  }
});

test("BUG: tombstoned spatial entries are never compacted, so space and delete cost grow with history", () => {
  // size stays at 1 throughout; storage must be O(size), not O(operations).
  for (const index of [
    new KdTree<number>({ dimensions: 2 }),
    new BallTree<number>({ dimensions: 2 }),
    new CoverTree<number>({ dimensions: 2 }),
    new SpatialHash<number>({ dimensions: 2 }),
  ]) {
    index.insert([0, 0], -1);
    for (let i = 0; i < 2000; i++) {
      index.insert([i, i], i);
      assert.equal(index.delete([i, i]), true);
    }
    assert.equal(index.size, 1);
    const stored = (index as unknown as { entries: unknown[] }).entries.length;
    assert.ok(stored <= 200, `${index.constructor.name} retains ${stored} entries for size 1`);
  }
});

test("BUG: SpatialHash enumerates up to 200k empty cells for a 5-point index (worse than the O(n) scan)", () => {
  const hash = new SpatialHash<number>({ dimensions: 2 });
  for (let i = 0; i < 5; i++) hash.insert([i, i], i);
  const cells = (hash as unknown as { _cells: Map<string, unknown> })._cells;
  let probes = 0;
  const get = cells.get.bind(cells);
  cells.get = (key: string) => { probes++; return get(key); };
  assert.deepEqual(hash.search({ min: [0, 0], max: [440, 440] }), [0, 1, 2, 3, 4]);
  assert.ok(probes <= 1000, `probed ${probes} cells for n = 5`);
});

test("BUG: MetricTree radius queries are linear on continuous (default Euclidean) data", () => {
  let calls = 0;
  const metric = (a: Point, b: Point): number => { calls++; return euclideanDistance(a, b); };
  function auditSeeded(seed: number): () => number {
    let state = seed >>> 0;
    return () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 0x100000000; };
  }
  const costs: number[] = [];
  for (const n of [2000, 16000]) {
    const random = auditSeeded(5);
    const tree = new MetricTree<number>({ dimensions: 2, metric });
    tree.build(Array.from({ length: n }, (_, i) => [[random() * 1000, random() * 1000], i] as const));
    tree.nearest([0, 0], 1); // force the lazy rebuild
    calls = 0;
    for (let q = 0; q < 200; q++) tree.range([random() * 1000, random() * 1000], 5);
    costs.push(calls / 200);
  }
  // 8x more points: an O(log n + k) radius query (k ~ 1) should cost well under 4x more.
  assert.ok((costs[1] as number) / (costs[0] as number) < 4, `distance calls ${costs.join(" -> ")}`);
});

/* ---- Phase 6 re-audit (2026-12-01): failing tests for regressions introduced by the first fix round ---- */

const auditRangeFactories: Array<() => PointIndex<string>> = [
  () => new KdTree<string>({ dimensions: 1 }),
  () => new RangeTreeD<string>({ dimensions: 1 }),
  () => new VantagePointTree<string>({ dimensions: 1 }),
  () => new MetricTree<string>({ dimensions: 1 }),
  () => new BallTree<string>({ dimensions: 1 }),
  () => new CoverTree<string>({ dimensions: 1 }),
  () => new SpatialHash<string>({ dimensions: 1 }),
];

test("BUG: range() reports points strictly outside the closed radius", () => {
  // 1-D distances are exact here: |1e10 + 5 - 0| = 10000000005 > 1e10 and 1.0000000005 > 1.
  for (const create of auditRangeFactories) {
    const index = create();
    index.insert([1e10 + 5], "far");
    index.insert([1.0000000005], "near");
    assert.deepEqual(index.range([0], 1e10), [{ value: "near", distance: 1.0000000005 }], index.constructor.name);
    assert.deepEqual(index.range([0], 1), [], index.constructor.name);
  }
});

test("BUG: euclideanDistance is not invariant under coordinate permutation, so equal-distance ties ignore insertion order", () => {
  assert.equal(euclideanDistance([0, 0, 0], [1, 5, 2]), euclideanDistance([0, 0, 0], [1, 2, 5]));
  const kd = new KdTree<string>({ dimensions: 3 });
  kd.insert([1, 5, 2], "first");
  kd.insert([1, 2, 5], "second");
  assert.deepEqual(kd.nearest([0, 0, 0], 2).map((result) => result.value), ["first", "second"]);
});

/* ---- Phase 6 re-audit round 3 (2026-12-01): failing tests for bugs found after the second fix round ---- */

test("BUG: euclideanDistance underflows to 0 for distinct finite points, so an exact match loses its rank", () => {
  // 1e-200 ** 2 underflows to 0; the 1-D branch already returns the correct 1e-200.
  assert.equal(euclideanDistance([0, 0], [1e-200, 0]), 1e-200);
  const factories: Array<() => PointIndex<string>> = [
    () => new KdTree<string>({ dimensions: 2 }),
    () => new RangeTreeD<string>({ dimensions: 2 }),
    () => new VantagePointTree<string>({ dimensions: 2 }),
    () => new MetricTree<string>({ dimensions: 2 }),
    () => new BallTree<string>({ dimensions: 2 }),
    () => new CoverTree<string>({ dimensions: 2 }),
    () => new SpatialHash<string>({ dimensions: 2 }),
  ];
  for (const create of factories) {
    const index = create();
    index.insert([0, 0], "origin");
    index.insert([1e-200, 0], "target");
    assert.deepEqual(index.nearest([1e-200, 0], 1), [{ value: "target", distance: 0 }], index.constructor.name);
    assert.deepEqual(index.range([0, 0], 0).map((result) => result.value), ["origin"], index.constructor.name);
  }
});

test("BUG: spatial delete compacts the whole entry list every 32 deletions, so delete is O(n) amortized", () => {
  // Contract: SpatialHash delete O(1) average, KdTree O(log n) average. White-box: count how often the
  // private entry array is replaced by a full-list compaction; compacting only once tombstones reach the
  // live size would not compact at all here.
  for (const index of [
    new SpatialHash<number>({ dimensions: 2 }),
    new KdTree<number>({ dimensions: 2 }),
  ]) {
    index.build(Array.from({ length: 10_000 }, (_, i) => [[i, i], i] as const));
    const view = index as unknown as { entries: unknown[] };
    let compactions = 0;
    let current = view.entries;
    for (let i = 0; i < 320; i++) {
      assert.equal(index.delete([i, i]), true);
      if (view.entries !== current) { compactions++; current = view.entries; }
    }
    assert.ok(compactions <= 1, `${index.constructor.name}: ${compactions} full-list compactions for 320 deletes at n = 10000`);
  }
});

/* ---- Phase 6 re-audit round 4 (2026-12-02): failing tests for bugs found after the third fix round ---- */

test("BUG: euclideanDistance loses precision when squared terms are subnormal, so nearest picks the farther point", () => {
  // True distances: |A| = 3e-162 * sqrt(2) = 4.2426e-162 < |B| = 4.3e-162. Both squared sums are
  // subnormal (> 0), so the hypot fallback is skipped and both round to 4.4455e-162.
  const A = [3e-162, 3e-162];
  const B = [4.3e-162, 0];
  assert.ok(euclideanDistance([0, 0], A) < euclideanDistance([0, 0], B));
  const factories: Array<() => PointIndex<string>> = [
    () => new KdTree<string>({ dimensions: 2 }),
    () => new RangeTreeD<string>({ dimensions: 2 }),
    () => new VantagePointTree<string>({ dimensions: 2 }),
    () => new MetricTree<string>({ dimensions: 2 }),
    () => new BallTree<string>({ dimensions: 2 }),
    () => new CoverTree<string>({ dimensions: 2 }),
    () => new SpatialHash<string>({ dimensions: 2 }),
  ];
  for (const create of factories) {
    const index = create();
    index.insert(B, "B");
    index.insert(A, "A");
    assert.equal(index.nearest([0, 0], 1)[0]?.value, "A", index.constructor.name);
  }
});

test("BUG: linear-scan nearest(k) is O(n·k) because the top-k collector splices into an array", () => {
  // Contract: RangeTreeD nearest O(n), SpatialHash nearest O(n log k). Count array elements shifted
  // by splice during one nearest(q, n) call on 20,000 points; O(n log k) allows ~n·log2(n) work.
  for (const create of [
    () => new RangeTreeD<number>({ dimensions: 2 }),
    () => new SpatialHash<number>({ dimensions: 2 }),
  ]) {
    const n = 20_000;
    let state = 1;
    const random = (): number => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 0x100000000;
    };
    const index = create();
    index.build(Array.from({ length: n }, (_, i) => [[random(), random()], i] as const));
    index.nearest([0.5, 0.5], 1); // force any lazy rebuild outside the measured call
    const splice = Array.prototype.splice;
    let shifted = 0;
    Array.prototype.splice = function (this: unknown[], start: number, ...rest: unknown[]) {
      shifted += Math.max(0, this.length - start);
      return splice.call(this, start, ...(rest as [number, ...unknown[]]));
    } as typeof splice;
    try {
      assert.equal(index.nearest([0.5, 0.5], n).length, n);
    } finally {
      Array.prototype.splice = splice;
    }
    assert.ok(shifted <= 20 * n * Math.log2(n), `${index.constructor.name}: ${shifted} elements shifted`);
  }
});

test("BUG: ball and cover box search prunes reachable nodes when the squared box distance overflows", () => {
  // Old prune: sqrt(boxDistance²) with 1e300² = Infinity > radius 1e300, so [1e300, 0] was lost.
  const ball = new BallTree<string>({ dimensions: 2, leafSize: 2 });
  ball.build([[[0, 0], "origin"], [[1e300, 0], "far"]]);
  assert.deepEqual(ball.search({ min: [1e300, 0], max: [1e300, 0] }), ["far"]);
  const cover = new CoverTree<string>({ dimensions: 2 });
  cover.insert([0, 0], "origin");
  cover.insert([1e300, 0], "far");
  assert.deepEqual(cover.search({ min: [1e300, 0], max: [1e300, 0] }), ["far"]);
});

test("euclideanDistance is permutation-invariant for non-integer coordinates", () => {
  for (const [a, b, c] of [
    [0.1, 0.2, 0.5],
    [0.3, 0.7, 1.1],
    [1e-160, 3e-161, 2e-160],
    [1e200, 3e199, 7e199],
  ] as const) {
    const expected = euclideanDistance([0, 0, 0], [a, b, c]);
    for (const permutation of [[a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]]) {
      assert.equal(euclideanDistance([0, 0, 0], permutation), expected);
    }
  }
  const wide = Array.from({ length: 40 }, (_, i) => (i + 1) * 0.1);
  assert.equal(
    euclideanDistance(new Array(40).fill(0), wide),
    euclideanDistance(new Array(40).fill(0), [...wide].reverse()),
  );
});

test("vantage-point and metric trees stay shallow on a duplicated orthonormal basis", () => {
  // Every point has one duplicate at distance 0 and all others at sqrt(2): each median split can
  // only peel off one pair, which used to build an n/2-deep chain in O(n²).
  const dimensions = 200;
  const entries: Array<[number[], string]> = [];
  for (let axis = 0; axis < dimensions; axis++) {
    const point = new Array<number>(dimensions).fill(0);
    point[axis] = 1;
    entries.push([point, `a${axis}`], [point.slice(), `b${axis}`]);
  }
  type Shape = { left?: Shape | null; right?: Shape | null; children?: Map<number, Shape> };
  const height = (node: Shape | null | undefined): number => {
    if (node === null || node === undefined) {
      return 0;
    }
    const kids = node.children !== undefined ? [...node.children.values()] : [node.left, node.right];
    return 1 + Math.max(0, ...kids.map(height));
  };
  const query = new Array<number>(dimensions).fill(0);
  query[7] = 1;
  for (const index of [
    new VantagePointTree<string>({ dimensions }),
    new MetricTree<string>({ dimensions }),
  ]) {
    index.build(entries);
    assert.deepEqual(index.nearest(query, 2).map((result) => result.value), ["a7", "b7"]);
    assert.equal(index.validate(), true);
    const root = (index as unknown as { _root: Shape })._root;
    assert.ok(height(root) <= 2 * Math.ceil(Math.log2(entries.length + 1)) + 10, `${index.constructor.name} height ${height(root)}`);
  }
});

test("RangeTreeD stores no per-node arrays in one dimension (O(n) space)", () => {
  const tree = new RangeTreeD<number>({ dimensions: 1 });
  tree.build(Array.from({ length: 1000 }, (_, i) => [[(i * 37) % 1000], i] as const));
  const expected = Array.from({ length: 1000 }, (_, i) => i).filter(
    (i) => (i * 37) % 1000 >= 10 && (i * 37) % 1000 <= 14,
  );
  assert.deepEqual(tree.search({ min: [10], max: [14] }), expected);
  type RangeShape = { left: RangeShape | null; right: RangeShape | null; sorted: unknown[] | null };
  let stored = 0;
  const stack = [(tree as unknown as { _root: RangeShape })._root];
  while (stack.length > 0) {
    const node = stack.pop() as RangeShape;
    stored += node.sorted?.length ?? 0;
    if (node.left !== null) stack.push(node.left);
    if (node.right !== null) stack.push(node.right);
  }
  assert.equal(stored, 0);
  assert.equal(tree.validate(), true);
});
