import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

import {
  BallTree,
  CoverTree,
  KdTree,
  MetricTree,
  RangeTreeD,
  SpatialHash,
  VantagePointTree,
  euclideanDistance,
} from "../../src/index.ts";
import * as library from "../../src/index.ts";
import * as spatialModule from "../../src/spatial/index.ts";
import { quickselect } from "../../src/spatial/geometry.ts";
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
      TypeError, // malformed payloads are TypeError (common contract), not RangeError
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

test("BUG: MetricTree is exported as BKTree/BurkhardKellerTree though it is not a Burkhard-Keller tree", () => {
  // A BK-tree keys children by exact integer distance to the pivot; MetricTree splits at the
  // median distance into two children, so the misleading alias names are no longer exported.
  for (const name of ["BKTree", "BurkhardKellerTree"]) {
    assert.equal(name in spatialModule, false, `spatial exports ${name}`);
    assert.equal(name in library, false, `index exports ${name}`);
  }
  // Payloads written under the former alias names were always tagged "MetricTree" and still load.
  const source = new MetricTree<string>({ dimensions: 2 });
  source.build([[[0, 0], "a"], [[3, 4], "b"]]);
  const payload = source.serialize();
  assert.equal(JSON.parse(payload).type, "MetricTree");
  const tree = MetricTree.deserialize<string>(payload);
  assert.deepEqual(tree.nearest([3, 3], 1), [{ value: "b", distance: 1 }]);
  assert.equal(tree.validate(), true);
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

/* ---- Phase 6 Part 15 audit (2026-12-08): confirmed bugs ---- */

const metricFactories1D: Array<() => PointIndex<string>> = [
  () => new VantagePointTree<string>({ dimensions: 1 }),
  () => new MetricTree<string>({ dimensions: 1 }),
  () => new BallTree<string>({ dimensions: 1 }),
  () => new CoverTree<string>({ dimensions: 1 }),
];

test("BUG: VantagePointTree and MetricTree nearest() drops results whose distance overflows to Infinity", () => {
  // |-1.4e308 - 1.5e308| and |-1.4e308 - 1e308| exceed the double range, so both distances are
  // Infinity. The old prune computed Infinity - Infinity = NaN and skipped the inside subtree.
  for (const create of metricFactories1D) {
    const index = create();
    index.insert([1.5e308], "a");
    index.insert([-1.5e308], "b");
    index.insert([-1e308], "c");
    index.insert([1e308], "d");
    assert.deepEqual(
      index.nearest([-1.4e308], 4).map((result) => result.value),
      ["b", "c", "a", "d"],
      index.constructor.name,
    );
  }
});

test("BUG: validate() rejects valid metric trees whose radii overflow to Infinity", () => {
  for (const create of metricFactories1D) {
    const index = create();
    index.insert([1.5e308], "a");
    index.insert([-1.5e308], "b");
    index.insert([0], "c");
    index.nearest([0], 1); // build lazily rebuilt trees
    assert.equal(index.validate(), true, index.constructor.name);
  }
});

test("BUG: deleting one of m duplicate points costs Θ(m), so removing a run of duplicates is quadratic", () => {
  // Contract: Ball/Cover/VP/Metric/RangeTreeD delete is O(1) recorded. White-box: count reads of
  // entry.value (the old delete scanned the coordinate's whole bucket) and elements shifted by
  // Array#splice (the old delete spliced the bucket's front).
  const m = 3000;
  for (const index of [
    new BallTree<number>({ dimensions: 2 }),
    new MetricTree<number>({ dimensions: 2 }),
    new KdTree<number>({ dimensions: 2 }),
  ]) {
    index.build(Array.from({ length: m }, (_, i) => [[1, 1], i] as const));
    let reads = 0;
    for (const entry of (index as unknown as { entries: Array<{ value: number }> }).entries) {
      const value = entry.value;
      Object.defineProperty(entry, "value", { get: () => { reads++; return value; }, configurable: true });
    }
    const splice = Array.prototype.splice;
    let shifted = 0;
    Array.prototype.splice = function (this: unknown[], start: number, ...rest: unknown[]) {
      shifted += Math.max(0, this.length - start);
      return splice.call(this, start, ...(rest as [number, ...unknown[]]));
    } as typeof splice;
    try {
      for (let i = m - 1; i >= m - 500; i--) {
        assert.equal(index.delete([1, 1], i), true);
      }
      for (let i = 0; i < 1000; i++) {
        assert.equal(index.delete([1, 1]), true);
      }
    } finally {
      Array.prototype.splice = splice;
    }
    assert.equal(index.size, m - 1500);
    assert.ok(reads <= 50 * 1500, `${index.constructor.name}: ${reads} value reads for 1500 deletes`);
    assert.ok(shifted <= 50 * 1500, `${index.constructor.name}: ${shifted} elements shifted for 1500 deletes`);
    assert.equal(index.validate(), true);
    assert.deepEqual(index.toArray().slice(0, 2), [1000, 1001]);
  }
});

test("BUG: SpatialHash answers a 9-cell query next to one dense cell with a full linear scan", () => {
  // Contract: box search O(cells + k). The old fallback compared the 9 enumerated cells with the 2
  // occupied cells and scanned all 20,001 entries instead.
  const hash = new SpatialHash<number>({ dimensions: 2 });
  for (let i = 0; i < 20_000; i++) hash.insert([(i % 100) / 100, Math.floor(i / 100) / 200], i);
  hash.insert([5.5, 5.5], -1);
  const view = hash as unknown as { scanBounds: unknown; scanRange: unknown };
  view.scanBounds = () => assert.fail("search fell back to a linear scan");
  view.scanRange = () => assert.fail("range fell back to a linear scan");
  assert.deepEqual(hash.search({ min: [5, 5], max: [7.5, 7.5] }), [-1]);
  assert.deepEqual(hash.range([6, 6], 1).map((result) => result.value), [-1]);
});

test("BUG: BallTree nearest-neighbour cost grows polynomially with n", () => {
  // Contract: nearest O(log n) average. The old tree centered each ball on an arbitrary first entry
  // and widened radii by d(center, child) + child.radius per level, so distance evaluations per
  // query grew ~n^0.3 (about 3.8x for 64x more points); a logarithmic cost grows ~1.6x.
  let calls = 0;
  const metric = (a: Point, b: Point): number => { calls++; return euclideanDistance(a, b); };
  for (const mode of ["build", "insert"] as const) {
    const costs: number[] = [];
    for (const n of [1000, 64_000]) {
      const random = seeded(11);
      const points = Array.from({ length: n }, () => [random() * 1000, random() * 1000]);
      const tree = new BallTree<number>({ dimensions: 2, metric });
      if (mode === "build") tree.build(points.map((p, i) => [p, i] as const));
      else points.forEach((p, i) => tree.insert(p, i));
      calls = 0;
      for (let q = 0; q < 200; q++) tree.nearest([random() * 1000, random() * 1000], 1);
      costs.push(calls / 200);
    }
    assert.ok((costs[1] as number) / (costs[0] as number) < 2.4, `${mode}: distance calls ${costs.join(" -> ")}`);
  }
});

test("BUG: validate() misses a tree that stores one live entry twice and drops another", () => {
  // Contract: validate() checks point membership. The old checks only counted active entries.
  const corrupt: Array<[PointIndex<number>, (index: PointIndex<number>) => void]> = [
    [new KdTree<number>({ dimensions: 2 }), (index) => {
      const root = (index as unknown as { _root: { entry: unknown; left: { entry: unknown } | null; right: { entry: unknown } | null } })._root;
      (root.left ?? root.right as { entry: unknown }).entry = root.entry;
    }],
    [new RangeTreeD<number>({ dimensions: 2 }), (index) => {
      const root = (index as unknown as { _root: { entry: unknown; left: { entry: unknown } | null; right: { entry: unknown } | null } })._root;
      const child = (root.left ?? root.right) as { entry: unknown };
      Object.defineProperty(child, "entry", { value: root.entry });
    }],
    [new VantagePointTree<number>({ dimensions: 2 }), (index) => {
      const root = (index as unknown as { _root: { entry: unknown; left: { entry: unknown } | null; right: { entry: unknown } | null } })._root;
      Object.defineProperty(root.left ?? root.right, "entry", { value: root.entry });
    }],
    [new MetricTree<number>({ dimensions: 2 }), (index) => {
      const root = (index as unknown as { _root: { entry: unknown; children: Map<number, { entry: unknown }> } })._root;
      Object.defineProperty([...root.children.values()][0], "entry", { value: root.entry });
    }],
    [new BallTree<number>({ dimensions: 2 }), (index) => {
      type Ball = { entries: unknown[] | null; children: Ball[] | null };
      const leaves: Ball[] = [];
      const stack = [(index as unknown as { _root: Ball })._root];
      while (stack.length > 0) {
        const node = stack.pop() as Ball;
        if (node.entries !== null) leaves.push(node); else stack.push(...(node.children as Ball[]));
      }
      (leaves[1] as Ball).entries = [...((leaves[0] as Ball).entries as unknown[])];
    }],
    [new CoverTree<number>({ dimensions: 2 }), (index) => {
      const root = (index as unknown as { _root: { entry: unknown; children: Array<{ entry: unknown }> } })._root;
      (root.children[0] as { entry: unknown }).entry = root.entry;
    }],
  ];
  for (const [index, damage] of corrupt) {
    // Duplicate coordinates keep the damage invisible to split, radius, and cover checks.
    const pairs: Array<readonly [number[], number]> = Array.from({ length: 8 }, (_, i) => [[3, 3], i] as const);
    pairs.push([[0, 0], 8], [[9, 9], 9]);
    index.build(pairs);
    index.nearest([0, 0], 1);
    assert.equal(index.validate(), true, index.constructor.name);
    damage(index);
    assert.notEqual(index.validate(), true, `${index.constructor.name} after corruption`);
  }
});

test("BUG: RangeTreeD validate() misses a secondary sorted array that holds a foreign entry", () => {
  const tree = new RangeTreeD<number>({ dimensions: 2 });
  tree.build(Array.from({ length: 16 }, (_, i) => [[i, i % 4], i] as const));
  assert.equal(tree.validate(), true);
  type Entry = { point: number[]; seq: number };
  type Node = { sorted: Entry[] | null; left: Node | null };
  const root = (tree as unknown as { _root: Node })._root;
  const leftSorted = (root.left as Node).sorted as Entry[];
  const rootSorted = root.sorted as Entry[];
  // Swap in an entry from outside the left subtree with the same last coordinate and a later
  // sequence, so the array keeps its length and its (coordinate, sequence) order.
  const victim = leftSorted[1] as Entry;
  const outsider = rootSorted.find(
    (entry) => !leftSorted.includes(entry) && entry.point[1] === victim.point[1] && entry.seq > victim.seq,
  );
  assert.ok(outsider !== undefined);
  leftSorted[1] = outsider;
  assert.notEqual(tree.validate(), true);
});

test("BUG: validate() misses a corrupted exact-coordinate delete index", () => {
  for (const variant of variants) {
    const index = variant.create();
    index.insert([1, 2], "a");
    index.insert([3, 4], "b");
    (index as unknown as { _byPoint: Map<string, unknown> })._byPoint.delete("1,2");
    assert.notEqual(index.validate(), true, variant.name);
  }
});

test("BUG: quickselect is quadratic on adversarial input, so median-split builds are O(n²) worst case", () => {
  // McIlroy's adversary fixes element values lazily so median-of-three pivots always land near an
  // end; replaying its input must still take O(n) comparisons.
  for (const n of [4000, 16000]) {
    const gas = n;
    const values = new Array<number>(n).fill(gas);
    let solid = 0;
    let candidate = -1;
    quickselect(Array.from({ length: n }, (_, i) => i), n >> 1, (x: number, y: number) => {
      if (values[x] === gas && values[y] === gas) {
        if (x === candidate) values[x] = solid++; else values[y] = solid++;
      }
      if (values[x] === gas) candidate = x; else if (values[y] === gas) candidate = y;
      return (values[x] as number) - (values[y] as number);
    });
    for (let i = 0; i < n; i++) if (values[i] === gas) values[i] = solid++;
    let comparisons = 0;
    const input = values.slice();
    quickselect(input, n >> 1, (a, b) => { comparisons++; return a - b; });
    assert.equal(input[n >> 1], [...values].sort((a, b) => a - b)[n >> 1]);
    assert.ok(comparisons <= 40 * n, `n = ${n}: ${comparisons} comparisons`);
  }
});

test("BUG: deserialize throws RangeError instead of TypeError for a wrong-dimension payload point", () => {
  for (const variant of variants) {
    const json = JSON.stringify({ type: variant.type, version: 1, dimensions: 2, ...(variant.type === "SpatialHash" ? { cellSize: 1 } : {}), entries: [[[1, 2, 3], "x"]] });
    assert.throws(() => variant.deserialize(json), TypeError, variant.name);
  }
});

/** Test-side view of a cover-tree node; the checks below do not trust the library's validate(). */
interface CoverView {
  entry: { point: number[]; value: unknown; active: boolean };
  level: number;
  radius: number;
  parentDistance: number;
  parent: CoverView | null;
  children: CoverView[];
  bucket: Array<{ point: number[]; value: unknown; active: boolean }>;
}

function coverNodes(tree: CoverTree<unknown>): CoverView[] {
  const root = (tree as unknown as { _root: CoverView | null })._root;
  const nodes: CoverView[] = [];
  const stack = root === null ? [] : [root];
  while (stack.length > 0) {
    const node = stack.pop() as CoverView;
    nodes.push(node);
    stack.push(...node.children);
  }
  return nodes;
}

/** Brute-force check of the base-2 cover-tree invariants over every node pair. */
function coverInvariantViolation(
  tree: CoverTree<unknown>,
  distance: (a: Point, b: Point) => number,
): string | null {
  const nodes = coverNodes(tree);
  for (const node of nodes) {
    for (const child of node.children) {
      if (!(child.level < node.level)) return `nesting: child level ${child.level} under ${node.level}`;
      if (!(distance(node.entry.point, child.entry.point) <= 2 ** (child.level + 1))) {
        return `covering: child on level ${child.level}`;
      }
    }
  }
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i] as CoverView;
      const b = nodes[j] as CoverView;
      if (!(distance(a.entry.point, b.entry.point) > 2 ** Math.min(a.level, b.level))) {
        return `separation: levels ${a.level} and ${b.level}`;
      }
    }
  }
  return null;
}

test("BUG: CoverTree does not enforce the cover-tree separation invariant", () => {
  // Base 2: two distinct nodes whose lower level is L must be more than 2^L apart. The simplified
  // tree attached 1 and 2 as nodes on levels 1 and 0 at distance 1 from each other.
  const tree = new CoverTree<string>({ dimensions: 1 });
  for (const x of [0, 4, 1, 2, 3, 5, 6, 7]) tree.insert([x], `p${x}`);
  assert.equal(coverInvariantViolation(tree, euclideanDistance), null);
  assert.equal(tree.validate(), true);
});

test("CoverTree keeps nesting, covering, and separation through inserts, deletes, and rebuilds", () => {
  const manhattanMetric = (a: Point, b: Point): number =>
    a.reduce((sum, x, i) => sum + Math.abs(x - (b[i] as number)), 0);
  const generators: Array<[string, (random: () => number, d: number) => number[]]> = [
    ["grid", (random, d) => Array.from({ length: d }, () => Math.floor(random() * 6))],
    ["continuous", (random, d) => Array.from({ length: d }, () => random() * 10)],
    ["tiny", (random, d) => Array.from({ length: d }, () => random() * 1e-300)],
    ["huge", (random, d) => Array.from({ length: d }, () => (2 * random() - 1) * 1.7e308)],
    ["mixed", (random, d) => Array.from({ length: d }, () => (random() < 0.5 ? 1e-300 : 1e300) * random())],
    ["geometric", (random, d) => Array.from({ length: d }, () => 2 ** -Math.floor(random() * 1074))],
  ];
  for (const [name, generate] of generators) {
    for (const custom of name === "huge" || name === "mixed" ? [false] : [false, true]) {
      for (const d of [1, 2, 3]) {
        const random = seeded(name.length * 131 + d * 7 + (custom ? 1 : 0));
        const tree = new CoverTree<number>(custom ? { dimensions: d, metric: manhattanMetric } : { dimensions: d });
        const metric = custom ? manhattanMetric : euclideanDistance;
        const live: Array<{ point: number[]; value: number }> = [];
        for (let op = 0; op < 220; op++) {
          if (live.length === 0 || random() < 0.7) {
            const point = generate(random, d);
            tree.insert(point, op);
            live.push({ point, value: op });
          } else {
            const index = Math.floor(random() * live.length);
            const victim = live[index] as { point: number[]; value: number };
            assert.equal(tree.delete(victim.point, victim.value), true);
            live.splice(index, 1);
          }
          if (op % 20 !== 19) continue;
          const label = `${name} d=${d}${custom ? " custom" : ""} op=${op}`;
          assert.equal(tree.validate(), true, label);
          assert.equal(coverInvariantViolation(tree as CoverTree<unknown>, metric), null, label);
          const query = generate(random, d);
          const expected = live
            .map((entry) => ({ value: entry.value, distance: metric(query, entry.point) }))
            .sort((a, b) => a.distance - b.distance || a.value - b.value);
          assert.deepEqual(tree.nearest(query, 5), expected.slice(0, 5), label);
          const radius = Math.min(expected[Math.floor(expected.length / 2)]?.distance ?? 0, Number.MAX_VALUE);
          assert.deepEqual(tree.range(query, radius), expected.filter((entry) => entry.distance <= radius), label);
        }
      }
    }
  }
});

test("CoverTree validate() detects nesting, covering, separation, and parent-distance corruption", () => {
  const build = (): CoverTree<number> => {
    const tree = new CoverTree<number>({ dimensions: 2 });
    const random = seeded(99);
    for (let i = 0; i < 200; i++) tree.insert([random() * 100, random() * 100], i);
    assert.equal(tree.validate(), true);
    return tree;
  };
  const withChild = (tree: CoverTree<number>): { parent: CoverView; child: CoverView } => {
    const parent = coverNodes(tree as CoverTree<unknown>).find((node) => node.children.length > 0 && node.parent !== null) as CoverView;
    return { parent, child: parent.children[0] as CoverView };
  };

  // Nesting: a child raised to its parent's level.
  let tree = build();
  let { parent, child } = withChild(tree);
  child.level = parent.level;
  assert.match(String(tree.validate()), /nesting/);

  // Covering: a child lowered until its parent is farther than 2^(level+1).
  tree = build();
  ({ child } = withChild(tree));
  child.level = Math.floor(Math.log2(child.parentDistance)) - 2;
  for (const grandchild of child.children) grandchild.level = Math.min(grandchild.level, child.level - 1);
  assert.match(String(tree.validate()), /covering/);

  // Separation: a leaf raised just below its parent, which keeps nesting and covering intact but
  // puts it on a level where another node is within the separation distance.
  tree = build();
  const leaves = coverNodes(tree as CoverTree<unknown>).filter((node) => node.children.length === 0 && node.parent !== null);
  let separated = false;
  for (const leaf of leaves) {
    const original = leaf.level;
    leaf.level = (leaf.parent as CoverView).level - 1;
    const result = tree.validate();
    if (result !== true) {
      assert.match(String(result), /separation/);
      separated = true;
      break;
    }
    leaf.level = original;
  }
  assert.ok(separated, "some leaf raise must break separation");

  // Cached parent distance drifting from the metric.
  tree = build();
  ({ child } = withChild(tree));
  child.parentDistance *= 2;
  assert.match(String(tree.validate()), /parent distance/);
});

test("CoverTree buckets coincident points and survives deleting bucket owners", () => {
  const tree = new CoverTree<string>({ dimensions: 2 });
  tree.insert([1, 1], "a");
  tree.insert([5, 5], "b");
  tree.insert([1, 1], "c");
  tree.insert([1, 1], "d");
  const nodes = coverNodes(tree as CoverTree<unknown>);
  assert.equal(nodes.length, 2);
  const home = nodes.find((node) => node.entry.point[0] === 1) as CoverView;
  assert.deepEqual(home.bucket.map((entry) => entry.value), ["c", "d"]);
  assert.equal(tree.delete([1, 1], "a"), true);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.nearest([1, 1], 3), [
    { value: "c", distance: 0 },
    { value: "d", distance: 0 },
    { value: "b", distance: Math.hypot(4, 4) },
  ]);
  assert.deepEqual(tree.search({ min: [0, 0], max: [2, 2] }), ["c", "d"]);
});

test("CoverTree tombstone rebuild re-establishes the invariants over live centers", () => {
  const tree = new CoverTree<number>({ dimensions: 2 });
  const random = seeded(7);
  const points = Array.from({ length: 300 }, () => [Math.floor(random() * 40), Math.floor(random() * 40)]);
  points.forEach((point, i) => tree.insert(point, i));
  for (let i = 0; i < 200; i++) {
    assert.equal(tree.delete(points[i] as number[], i), true);
    if (i % 25 === 0) assert.equal(tree.validate(), true);
  }
  // Rebuilds ran whenever tombstones reached 64 and half the live count, so fewer dead centers remain.
  const dead = coverNodes(tree as CoverTree<unknown>).filter((node) => !node.entry.active).length;
  assert.ok(dead < 64, `${dead} dead centers`);
  assert.equal(tree.validate(), true);
  assert.equal(coverInvariantViolation(tree as CoverTree<unknown>, euclideanDistance), null);
  const live = points.slice(200).map((point, i) => ({ value: i + 200, distance: euclideanDistance([20, 20], point) }));
  live.sort((a, b) => a.distance - b.distance || a.value - b.value);
  assert.deepEqual(tree.nearest([20, 20], 7), live.slice(0, 7));
});
