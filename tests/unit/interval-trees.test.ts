import test from "node:test";
import assert from "node:assert/strict";

import {
  AugmentedIntervalTree,
  BinaryIndexedTree,
  CenteredIntervalTree,
  FenwickTree,
  IntervalSegmentTree,
  IntervalTree,
  PrioritySearchTree,
  RangeMinimumQuery,
  RangeTree,
  RangeTree2D,
  RMQ,
  SegmentTree,
  SparseTable,
} from "../../src/index.ts";
import type {
  Interval,
  IntervalIndex,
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

interface IntervalVariant {
  readonly name: string;
  create(): IntervalIndex<string>;
  deserialize(json: unknown): IntervalIndex<string>;
}

const intervalVariants: IntervalVariant[] = [
  {
    name: "IntervalTree",
    create: () => new IntervalTree<string>({ seed: 11 }),
    deserialize: (json) => IntervalTree.deserialize<string>(json),
  },
  {
    name: "CenteredIntervalTree",
    create: () => new CenteredIntervalTree<string>({ seed: 12 }),
    deserialize: (json) => CenteredIntervalTree.deserialize<string>(json),
  },
  {
    name: "AugmentedIntervalTree",
    create: () => new AugmentedIntervalTree<string>({ seed: 13 }),
    deserialize: (json) =>
      AugmentedIntervalTree.deserialize<string>(json),
  },
  {
    name: "IntervalSegmentTree",
    create: () =>
      new IntervalSegmentTree<string>({
        coordinates: Array.from({ length: 21 }, (_value, index) => index),
      }),
    deserialize: (json) =>
      IntervalSegmentTree.deserialize<string>(json),
  },
];

interface ModelInterval {
  interval: Interval;
  value: string;
  seq: number;
  active: boolean;
}

function modelValues(
  model: readonly ModelInterval[],
  predicate: (entry: ModelInterval) => boolean,
): string[] {
  return model
    .filter((entry) => entry.active && predicate(entry))
    .map((entry) => entry.value);
}

function checkIntervalIndex(
  index: IntervalIndex<string>,
  model: readonly ModelInterval[],
  label: string,
): void {
  const active = model.filter((entry) => entry.active);
  assert.equal(index.size, active.length, `${label}: size`);
  assert.deepEqual(
    index.toArray(),
    active.map((entry) => [{ ...entry.interval }, entry.value]),
    `${label}: toArray`,
  );

  for (let point = -1; point <= 21; point++) {
    assert.deepEqual(
      index.stab(point),
      modelValues(
        model,
        (entry) =>
          entry.interval.lo <= point && point <= entry.interval.hi,
      ),
      `${label}: stab(${point})`,
    );
    assert.deepEqual(
      index.enclosing(point),
      modelValues(
        model,
        (entry) =>
          entry.interval.lo < point && point < entry.interval.hi,
      ),
      `${label}: enclosing(${point})`,
    );
  }

  const queries: Interval[] = [
    { lo: -2, hi: 2 },
    { lo: 3, hi: 3 },
    { lo: 4, hi: 9 },
    { lo: 10, hi: 13 },
    { lo: 18, hi: 30 },
    { lo: 20, hi: 20 },
  ];
  for (const query of queries) {
    assert.deepEqual(
      index.overlap(query),
      modelValues(
        model,
        (entry) =>
          entry.interval.lo <= query.hi &&
          query.lo <= entry.interval.hi,
      ),
      `${label}: overlap(${JSON.stringify(query)})`,
    );
  }
}

test("interval indexes match a linear model under randomized updates", () => {
  for (const variant of intervalVariants) {
    const index = variant.create();
    const model: ModelInterval[] = [];
    const random = seeded(0x1a2b + variant.name.length);
    let seq = 0;

    for (let step = 0; step < 120; step++) {
      if (model.filter((entry) => entry.active).length > 0 && random() < 0.35) {
        const candidates = model.filter((entry) => entry.active);
        const target = candidates[randomInt(random, 0, candidates.length - 1)] as ModelInterval;
        assert.equal(
          index.delete(target.interval, target.value),
          true,
          `${variant.name}: delete`,
        );
        target.active = false;
      } else {
        const lo = randomInt(random, 0, 20);
        const hi = randomInt(random, lo, 20);
        const interval = { lo, hi };
        const value = `${variant.name}-${seq}`;
        index.insert(interval, value);
        model.push({ interval, value, seq: seq++, active: true });
      }
      assert.equal(index.validate(), true, `${variant.name}: validate`);
      if (step % 7 === 0) {
        checkIntervalIndex(index, model, variant.name);
      }
    }

    checkIntervalIndex(index, model, variant.name);

    const serialized = index.serialize();
    const restored = variant.deserialize(serialized);
    assert.equal(restored.validate(), true, `${variant.name}: restored validate`);
    checkIntervalIndex(restored, model, `${variant.name} restored`);

    restored.clear();
    assert.equal(restored.size, 0);
    assert.equal(restored.validate(), true);
  }
});

test("interval indexes handle empty, touching, nested, and duplicate intervals", () => {
  for (const variant of intervalVariants) {
    const index = variant.create();
    index.insert({ lo: 2, hi: 5 }, "outer");
    index.insert({ lo: 2, hi: 5 }, "duplicate");
    index.insert({ lo: 3, hi: 4 }, "inner");
    index.insert({ lo: 5, hi: 8 }, "touch");
    index.insert({ lo: 7, hi: 7 }, "point");

    assert.deepEqual(index.stab(2), ["outer", "duplicate"]);
    assert.deepEqual(index.stab(5), ["outer", "duplicate", "touch"]);
    assert.deepEqual(index.stab(7), ["touch", "point"]);
    assert.deepEqual(index.enclosing(5), []);
    assert.deepEqual(index.overlap({ lo: 4, hi: 5 }), [
      "outer",
      "duplicate",
      "inner",
      "touch",
    ]);
    assert.deepEqual(index.delete({ lo: 2, hi: 5 }, "duplicate"), true);
    assert.deepEqual(index.stab(2), ["outer"]);
    assert.deepEqual(index.delete({ lo: 6, hi: 6 }), false);
    assert.equal(index.validate(), true, variant.name);
  }

  const empty = new IntervalTree<string>();
  assert.deepEqual(empty.stab(0), []);
  assert.deepEqual(empty.overlap({ lo: -1, hi: 1 }), []);
  assert.deepEqual(empty.enclosing(0), []);
  assert.equal(empty.validate(), true);

  assert.throws(() => empty.insert({ lo: 2, hi: 1 }, "bad"), RangeError);
  assert.throws(() => empty.stab(Number.NaN), TypeError);
});

test("IntervalSegmentTree rejects endpoints outside its fixed coordinates", () => {
  const tree = new IntervalSegmentTree<string>({ coordinates: [0, 5, 10] });
  tree.insert({ lo: 0, hi: 10 }, "all");
  tree.insert({ lo: 5, hi: 5 }, "point");
  assert.deepEqual(tree.stab(2), ["all"]);
  assert.deepEqual(tree.stab(5), ["all", "point"]);
  assert.deepEqual(tree.stab(10), ["all"]);
  assert.throws(
    () => tree.insert({ lo: 1, hi: 4 }, "bad"),
    RangeError,
  );
  const restored = IntervalSegmentTree.deserialize<string>(tree.serialize());
  assert.deepEqual(restored.stab(5), ["all", "point"]);
});

test("SegmentTree matches brute-force folds after point and range updates", () => {
  const values = [3, -1, 4, 1, -5, 9, 2, 6];
  const tree = new SegmentTree<number>();
  tree.build(values);
  const model = values.slice();

  const fold = (lo: number, hi: number): number =>
    model.slice(lo, hi).reduce((total, value) => total + value, 0);

  for (let lo = 0; lo <= model.length; lo++) {
    for (let hi = lo; hi <= model.length; hi++) {
      assert.equal(tree.query(lo, hi), fold(lo, hi), `query(${lo}, ${hi})`);
    }
  }

  const random = seeded(0x51a7);
  for (let step = 0; step < 100; step++) {
    if (random() < 0.5) {
      const index = randomInt(random, 0, model.length - 1);
      const value = randomInt(random, -10, 10);
      tree.update(index, value);
      model[index] = value;
    } else {
      const lo = randomInt(random, 0, model.length - 1);
      const hi = randomInt(random, lo + 1, model.length);
      const delta = randomInt(random, -5, 5);
      tree.rangeUpdate(lo, hi, delta);
      for (let index = lo; index < hi; index++) {
        model[index] = (model[index] as number) + delta;
      }
    }
    assert.equal(tree.validate(), true);
    if (step % 10 === 0) {
      assert.deepEqual(tree.toArray(), model);
      const lo = randomInt(random, 0, model.length);
      const hi = randomInt(random, lo, model.length);
      assert.equal(tree.query(lo, hi), fold(lo, hi));
    }
  }
  assert.deepEqual(tree.toArray(), model);

  const restored = SegmentTree.deserialize<number>(tree.serialize());
  assert.deepEqual(restored.toArray(), model);
  assert.equal(restored.validate(), true);
});

test("SegmentTree supports a custom aggregate and detects corruption", () => {
  const tree = new SegmentTree<number>({
    combine: (a, b) => Math.max(a, b),
    identity: Number.NEGATIVE_INFINITY,
  });
  tree.build([4, 1, 9, 3, 7]);
  assert.equal(tree.query(0, 5), 9);
  assert.equal(tree.query(1, 4), 9);
  tree.update(2, -2);
  assert.equal(tree.query(0, 5), 7);
  assert.equal(tree.query(3, 3), Number.NEGATIVE_INFINITY);
  assert.equal(tree.validate(), true);
  assert.throws(() => tree.rangeUpdate(0, 2, 1), /apply and compose/);

  const corrupt = new SegmentTree<number>();
  corrupt.build([1, 2, 3, 4]);
  (corrupt as unknown as { _tree: number[] })._tree[1] = 99;
  assert.equal(typeof corrupt.validate(), "string");
});

test("RangeTree queries and updates match a filtered, sorted model", () => {
  const random = seeded(0x7a9e);
  const entries = Array.from({ length: 80 }, (_value, index) => ({
    key: randomInt(random, -20, 20),
    value: index,
    seq: index,
    active: true,
  }));
  const tree = new RangeTree<number>();
  tree.build(entries.map((entry) => [entry.key, entry.value]));

  const expected = (lo: number, hi: number): number[] =>
    entries
      .filter((entry) => entry.active && entry.key >= lo && entry.key <= hi)
      .sort((a, b) => a.key - b.key || a.seq - b.seq)
      .map((entry) => entry.value);

  for (let lo = -25; lo <= 25; lo += 5) {
    for (let hi = lo; hi <= 25; hi += 5) {
      assert.deepEqual(tree.range(lo, hi), expected(lo, hi));
    }
  }

  for (let step = 0; step < 60; step++) {
    if (random() < 0.5) {
      const key = randomInt(random, -20, 20);
      const value = 1000 + step;
      tree.insert(key, value);
      entries.push({
        key,
        value,
        seq: entries.length,
        active: true,
      });
    } else {
      const candidates = entries.filter((entry) => entry.active);
      if (candidates.length > 0) {
        const target = candidates[randomInt(random, 0, candidates.length - 1)] as {
          key: number;
          value: number;
          active: boolean;
        };
        assert.equal(tree.delete(target.key, target.value), true);
        target.active = false;
      }
    }
    assert.equal(tree.validate(), true);
    const lo = randomInt(random, -20, 20);
    const hi = randomInt(random, lo, 20);
    assert.deepEqual(tree.range(lo, hi), expected(lo, hi));
  }

  const restored = RangeTree.deserialize<number>(tree.serialize());
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.validate(), true);
});

test("PrioritySearchTree three-sided queries match a filtered scan", () => {
  const tree = new PrioritySearchTree<number>({ seed: 21 });
  const points: Array<{ x: number; y: number; value: number; seq: number; active: boolean }> = [];
  const random = seeded(0x9c31);

  for (let index = 0; index < 90; index++) {
    const x = randomInt(random, 0, 30);
    const y = randomInt(random, 0, 30);
    tree.insert(x, y, index);
    points.push({ x, y, value: index, seq: index, active: true });
  }

  const expected = (xMin: number, xMax: number, yMax: number): number[] =>
    points
      .filter(
        (point) =>
          point.active &&
          point.x >= xMin &&
          point.x <= xMax &&
          point.y <= yMax,
      )
      .map((point) => point.value);

  for (let step = 0; step < 60; step++) {
    const xMin = randomInt(random, 0, 30);
    const xMax = randomInt(random, xMin, 30);
    const yMax = randomInt(random, 0, 30);
    assert.deepEqual(tree.query3Sided(xMin, xMax, yMax), expected(xMin, xMax, yMax));
    if (step % 9 === 0 && points.length > 0) {
      const candidates = points.filter((point) => point.active);
      const target = candidates[randomInt(random, 0, candidates.length - 1)] as {
        x: number;
        y: number;
        active: boolean;
      };
      assert.equal(tree.delete(target.x, target.y), true);
      target.active = false;
    }
    assert.equal(tree.validate(), true);
  }

  const restored = PrioritySearchTree.deserialize<number>(tree.serialize());
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(() => tree.query3Sided(5, 4, 0), RangeError);
  assert.throws(() => tree.query3Sided(10, 5, 10), RangeError);
});

test("FenwickTree prefix, range, update, and lowerBound match brute force", () => {
  const values = [1, 3, 5, 7, 9, 11, 13];
  const tree = new FenwickTree<number>(values);
  const model = values.slice();
  const prefix = (end: number): number =>
    model.slice(0, end).reduce((total, value) => total + value, 0);

  for (let end = 0; end <= model.length; end++) {
    assert.equal(tree.prefix(end), prefix(end));
  }
  for (let lo = 0; lo <= model.length; lo++) {
    for (let hi = lo; hi <= model.length; hi++) {
      assert.equal(tree.query(lo, hi), prefix(hi) - prefix(lo));
    }
  }
  tree.update(2, 10);
  model[2] = (model[2] as number) + 10;
  assert.deepEqual(tree.toArray(), model);

  for (let target = -2; target <= 60; target++) {
    let index = model.length;
    let total = 0;
    for (let position = 0; position < model.length; position++) {
      total += model[position] as number;
      if (total >= target) {
        index = position;
        break;
      }
    }
    assert.equal(tree.lowerBound(target), index, `lowerBound(${target})`);
  }

  assert.equal(tree.validate(), true);
  const restored = FenwickTree.deserialize<number>(tree.serialize());
  assert.deepEqual(restored.toArray(), model);
  assert.equal(restored.validate(), true);

  const alias = new BinaryIndexedTree<number>([2, 4, 6]);
  assert.equal(alias.prefix(3), 12);

  const corrupt = new FenwickTree<number>([1, 2, 3]);
  (corrupt as unknown as { _tree: number[] })._tree[1] = 99;
  assert.equal(typeof corrupt.validate(), "string");
});

test("SparseTable answers idempotent range aggregates", () => {
  const random = seeded(0x4d21);
  const values = Array.from({ length: 120 }, () => randomInt(random, -50, 50));
  const table = new SparseTable<number>(values);
  const maximum = new SparseTable<number>({
    combine: (a, b) => Math.max(a, b),
    identity: Number.NEGATIVE_INFINITY,
  });
  maximum.build(values);

  for (let step = 0; step < 200; step++) {
    const lo = randomInt(random, 0, values.length);
    const hi = randomInt(random, lo, values.length);
    const slice = values.slice(lo, hi);
    assert.equal(
      table.query(lo, hi),
      slice.length === 0 ? Number.POSITIVE_INFINITY : Math.min(...slice),
    );
    assert.equal(
      maximum.query(lo, hi),
      slice.length === 0 ? Number.NEGATIVE_INFINITY : Math.max(...slice),
    );
  }
  assert.equal(table.validate(), true);
  assert.equal(maximum.validate(), true);

  const restored = SparseTable.deserialize<number>(table.serialize());
  assert.deepEqual(restored.toArray(), values);
  assert.equal(restored.validate(), true);
});

test("RangeMinimumQuery returns leftmost minimum indexes", () => {
  const random = seeded(0x2f13);
  const values = Array.from({ length: 80 }, () => randomInt(random, 0, 8));
  const rmq = new RangeMinimumQuery<number>(values);
  const alias = new RMQ<number>(values);
  const noValues = new RangeMinimumQuery<number>({ compare: (a, b) => a - b });
  noValues.build(values);

  for (let step = 0; step < 200; step++) {
    const lo = randomInt(random, 0, values.length - 1);
    const hi = randomInt(random, lo + 1, values.length);
    let expected = lo;
    for (let index = lo + 1; index < hi; index++) {
      if ((values[index] as number) < (values[expected] as number)) {
        expected = index;
      }
    }
    assert.equal(rmq.query(lo, hi), expected, `query(${lo}, ${hi})`);
    assert.equal(alias.query(lo, hi), expected);
    assert.equal(noValues.query(lo, hi), expected);
    assert.equal(rmq.minimum(lo, hi), values[expected]);
  }
  assert.equal(rmq.length, values.length);
  assert.equal(rmq.validate(), true);
  assert.throws(() => rmq.query(4, 4), RangeError);
  assert.throws(() => rmq.query(5, 4), RangeError);

  const restored = RangeMinimumQuery.deserialize<number>(rmq.serialize());
  assert.deepEqual(restored.toArray(), values);
  assert.equal(restored.validate(), true);
});

test("RangeTreeD remains available through the Part 17 module", () => {
  const tree = new RangeTree2D<string>({ dimensions: 2 });
  tree.insert([1, 2], "a");
  tree.insert([4, 5], "b");
  assert.deepEqual(tree.range([0, 0], [3, 3]), ["a"]);
  assert.equal(tree.validate(), true);
});

test("validate detects a wrong subtree bound, a stale lazy tag, and misordered sorted view", () => {
  const augmented = new AugmentedIntervalTree<string>({ seed: 31 });
  augmented.insert({ lo: 0, hi: 10 }, "a");
  augmented.insert({ lo: 5, hi: 20 }, "b");
  augmented.insert({ lo: 30, hi: 40 }, "c");
  const root = (augmented as unknown as {
    _root: { maxHi: number };
  })._root;
  root.maxHi += 100;
  assert.equal(typeof augmented.validate(), "string");

  const segment = new SegmentTree<number>();
  segment.build([1, 2, 3, 4]);
  (segment as unknown as { _lazy: Array<number | undefined> })._lazy[1] = 5;
  assert.equal(typeof segment.validate(), "string");

  const range = new RangeTree<string>();
  range.build([[1, "a"], [2, "b"], [3, "c"]]);
  range.toArray();
  const sorted = (range as unknown as {
    sorted: Array<{ key: number }>;
  }).sorted;
  const first = sorted[0] as { key: number };
  sorted[0] = sorted[1] as { key: number };
  sorted[1] = first;
  assert.equal(typeof range.validate(), "string");
});
