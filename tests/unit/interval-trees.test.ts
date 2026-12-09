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

/* ---- Phase 6 mid-point audit (2026-12-01): failing tests that pin confirmed bugs ---- */

test("BUG: SegmentTree toArray/serialize compose ancestor and descendant lazy tags in the wrong order", () => {
  const tree = new SegmentTree<number>({
    combine: (a, b) => a + b,
    identity: 0,
    apply: (_aggregate, value, length) => value * length,
    compose: (_previous, next) => next,
  });
  tree.build([0, 0, 0, 0]);
  tree.rangeUpdate(0, 2, 1);
  tree.rangeUpdate(0, 4, 2);
  assert.equal(tree.query(0, 4), 8);
  assert.deepEqual(tree.toArray(), [2, 2, 2, 2]);
  assert.deepEqual(JSON.parse(tree.serialize()).values, [2, 2, 2, 2]);
});

test("BUG: SegmentTree.validate reports a false invariant failure after floating-point range adds", () => {
  const tree = new SegmentTree<number>([0.1]);
  tree.rangeUpdate(0, 1, 0.2);
  tree.rangeUpdate(0, 1, 0.3);
  assert.equal(tree.validate(), true);
});

test("BUG: FenwickTree.validate reports a false invariant failure after floating-point updates", () => {
  const tree = new FenwickTree<number>([0.1, 0.1]);
  tree.update(0, 0.1);
  tree.update(0, 0.3);
  assert.equal(tree.validate(), true);
});

test("BUG: interval deserialize throws TypeError (not RangeError) for a malformed reversed entry", () => {
  const cases: Array<[string, (json: string) => unknown]> = [
    ["IntervalTree", (json) => IntervalTree.deserialize(json)],
    ["AugmentedIntervalTree", (json) => AugmentedIntervalTree.deserialize(json)],
    ["IntervalSegmentTree", (json) => IntervalSegmentTree.deserialize(json)],
  ];
  for (const [type, deserialize] of cases) {
    const json = JSON.stringify({ type, version: 1, coordinates: [1, 2], entries: [[2, 1, "a"]] });
    assert.throws(() => deserialize(json), TypeError, type);
  }
});

/* ---- Phase 6 re-audit (2026-12-01): failing tests for bugs found after the first fix round ---- */

test("BUG: FenwickTree.lowerBound keeps rejecting after a negative value is restored to non-negative", () => {
  const tree = new FenwickTree<number>([1, 1]);
  tree.update(0, -2);
  tree.update(0, 2);
  assert.deepEqual(tree.toArray(), [1, 1]);
  assert.equal(tree.lowerBound(2), 1);
});

test("BUG: SegmentTree and FenwickTree validate report NaN leaves as corruption", () => {
  assert.equal(new SegmentTree<number>([1, Number.NaN, 2]).validate(), true);
  // Part 17 audit (2026-12-08): the default numeric Fenwick group now rejects NaN up front (a NaN
  // element made every range through a prefix difference NaN), so there is no NaN leaf to validate.
  assert.throws(() => new FenwickTree<number>([1, Number.NaN, 2]), TypeError);
});

test("BUG: validate tolerance hides real corruption of large integer aggregates", () => {
  const fenwick = new FenwickTree<number>([1e12, 1e12, 1e12, 1e12]);
  (fenwick as unknown as { _tree: number[] })._tree[4] += 1000;
  assert.equal(typeof fenwick.validate(), "string");

  const segment = new SegmentTree<number>([1e12, 1e12]);
  (segment as unknown as { _tree: number[] })._tree[1] += 1000;
  assert.equal(typeof segment.validate(), "string");
});

test("BUG: PrioritySearchTree nodes do not satisfy heap order on y", () => {
  const tree = new PrioritySearchTree<number>({ seed: 1 });
  for (let index = 0; index < 64; index++) {
    tree.insert(index, (index * 37) % 101, index);
  }
  type Node = { entry: { y: number }; left: Node | null; right: Node | null } | null;
  const violations = (node: Node): number => {
    if (node === null) return 0;
    let count = 0;
    for (const child of [node.left, node.right]) {
      if (child !== null && child.entry.y < node.entry.y) count++;
    }
    return count + violations(node.left) + violations(node.right);
  };
  assert.equal(violations((tree as unknown as { _root: Node })._root), 0);
});

/* ---- Phase 6 re-audit round 3 (2026-12-01): failing tests for bugs found after the second fix round ---- */

test("BUG: PrioritySearchTree degenerates to a path and overflows the stack on x/y-sorted input", () => {
  const tree = new PrioritySearchTree<number>();
  const count = 20_000;
  for (let index = 0; index < count; index++) {
    tree.insert(index, index, index);
  }
  assert.equal(tree.size, count);
  assert.deepEqual(tree.query3Sided(count - 1, count - 1, count), [count - 1]);
  assert.equal(tree.validate(), true);
});

test("BUG: FenwickTree.validate tolerance hides integer corruption below 2^53", () => {
  const tree = new FenwickTree<number>([1e15, 1e15]);
  (tree as unknown as { _tree: number[] })._tree[2] += 50;
  assert.equal(typeof tree.validate(), "string");
});

test("BUG: SegmentTree.validate reports a false failure after cancelling range adds", () => {
  const tree = new SegmentTree<number>([1e16, 1e16]);
  tree.rangeUpdate(0, 2, -1e16);
  tree.rangeUpdate(0, 1, 1);
  assert.deepEqual(tree.toArray(), [1, 0]);
  assert.equal(tree.validate(), true);
});

test("BUG: deleted interval entries are retained forever (space grows with history, not size)", () => {
  // Same white-box check as the spatial/quadtree tombstone tests: storage must be O(size).
  for (const index of [
    new IntervalTree<number>(),
    new AugmentedIntervalTree<number>(),
  ] as IntervalIndex<number>[]) {
    for (let step = 0; step < 2000; step++) {
      index.insert({ lo: step, hi: step + 1 }, step);
      assert.equal(index.delete({ lo: step, hi: step + 1 }, step), true);
    }
    assert.equal(index.size, 0);
    const stored = (index as unknown as { entries: unknown[] }).entries.length;
    assert.ok(stored <= 200, `${index.constructor.name} retains ${stored} entries for size 0`);
  }
});

/* ---- Phase 6 re-audit round 4 (2026-12-02): failing tests for bugs found after the third fix round ---- */

test("BUG: PrioritySearchTree.delete crashes when an emptied bucket node has two children", () => {
  const tree = new PrioritySearchTree<number>();
  for (let index = 0; index < 64; index++) {
    tree.insert(index, 0, index);
  }
  for (let step = 0; step < 64; step++) {
    const x = (step * 37) % 64;
    assert.equal(tree.delete(x, 0), true, `delete(${x}, 0)`);
    assert.equal(tree.validate(), true, `validate after delete(${x}, 0)`);
  }
  assert.equal(tree.size, 0);
  assert.deepEqual(tree.query3Sided(0, 63, 0), []);
});

test("BUG: SegmentTree.validate tolerance hides corruption of exact integer aggregates", () => {
  const tree = new SegmentTree<number>([4e15, 4e15]);
  (tree as unknown as { _tree: number[] })._tree[1] += 8;
  assert.equal(typeof tree.validate(), "string");
});

test("BUG: FenwickTree.validate reports a false failure after cancelling float updates", () => {
  const tree = new FenwickTree<number>([1e16, -1e16]);
  tree.update(0, 1);
  assert.equal(tree.validate(), true);
});

test("BUG: PrioritySearchTree and 1D RangeTree retain deleted entries forever (space grows with history)", () => {
  // Same white-box check as the other tombstone tests: storage must be O(size).
  const pst = new PrioritySearchTree<number>();
  const range = new RangeTree<number>();
  for (let step = 0; step < 2000; step++) {
    pst.insert(step, step, step);
    assert.equal(pst.delete(step, step), true);
    range.insert(step, step);
    assert.equal(range.delete(step, step), true);
  }
  assert.equal(pst.size, 0);
  assert.equal(range.size, 0);
  const pstStored = (pst as unknown as { _entries: unknown[] })._entries.length;
  const rangeStored = (range as unknown as { entries: unknown[] }).entries.length;
  assert.ok(pstStored <= 200, `PrioritySearchTree retains ${pstStored} entries for size 0`);
  assert.ok(rangeStored <= 200, `RangeTree retains ${rangeStored} entries for size 0`);
});

/* ---- Phase 6 fix round 5 (2026-12-02): regression tests for the round-4 fixes ---- */

test("PrioritySearchTree matches a filtered scan under equal-x, duplicate, insert, and delete churn", () => {
  const random = seeded(0x5e71);
  for (let trial = 0; trial < 20; trial++) {
    const tree = new PrioritySearchTree<number>({ seed: trial });
    const model: Array<{ x: number; y: number; value: number; active: boolean }> = [];
    for (let step = 0; step < 150; step++) {
      const live = model.filter((point) => point.active);
      if (live.length > 0 && random() < 0.4) {
        const pick = live[randomInt(random, 0, live.length - 1)] as { x: number; y: number };
        assert.equal(tree.delete(pick.x, pick.y), true);
        const first = model.find(
          (point) => point.active && point.x === pick.x && point.y === pick.y,
        ) as { active: boolean };
        first.active = false;
      } else {
        const x = randomInt(random, 0, 3);
        const y = randomInt(random, 0, 3);
        tree.insert(x, y, step);
        model.push({ x, y, value: step, active: true });
      }
      assert.equal(tree.validate(), true, `trial ${trial} step ${step}`);
      const xMin = randomInt(random, -1, 4);
      const xMax = randomInt(random, xMin, 4);
      const yMax = randomInt(random, -1, 4);
      assert.deepEqual(
        tree.query3Sided(xMin, xMax, yMax),
        model
          .filter(
            (point) =>
              point.active && point.x >= xMin && point.x <= xMax && point.y <= yMax,
          )
          .map((point) => point.value),
      );
    }
    assert.deepEqual(
      tree.toArray(),
      model.filter((point) => point.active).map((point) => [point.x, point.y, point.value]),
    );
  }
});

test("RangeTree delete removes the earliest matching entry and compaction keeps insertion order", () => {
  const tree = new RangeTree<string>();
  for (let step = 0; step < 100; step++) {
    tree.insert(step % 3, `v${step}`);
  }
  for (let step = 0; step < 90; step++) {
    assert.equal(tree.delete(step % 3), true);
  }
  assert.deepEqual(tree.range(0, 2), ["v90", "v93", "v96", "v99", "v91", "v94", "v97", "v92", "v95", "v98"]);
  assert.deepEqual(
    JSON.parse(tree.serialize()).entries.map((entry: [number, string]) => entry[1]),
    ["v90", "v91", "v92", "v93", "v94", "v95", "v96", "v97", "v98", "v99"],
  );
  assert.equal(tree.delete(1, "v91"), true);
  assert.equal(tree.delete(1, "v91"), false);
  assert.equal(tree.validate(), true);
});

test("SegmentTree and FenwickTree validate: exact on integers, rounding-aware on floats", () => {
  const random = seeded(0xf10a7);
  for (let trial = 0; trial < 300; trial++) {
    const scale = (): number => 10 ** randomInt(random, -3, 18);
    const values = Array.from({ length: 8 }, () => (random() - 0.5) * scale());
    const fenwick = new FenwickTree<number>(values);
    const segment = new SegmentTree<number>(values);
    for (let step = 0; step < 20; step++) {
      fenwick.update(randomInt(random, 0, 7), (random() - 0.5) * scale());
      const lo = randomInt(random, 0, 7);
      segment.rangeUpdate(lo, randomInt(random, lo + 1, 8), (random() - 0.5) * scale());
    }
    assert.equal(fenwick.validate(), true, `fenwick trial ${trial}`);
    assert.equal(segment.validate(), true, `segment trial ${trial}`);
  }

  const fenwick = new FenwickTree<number>([3e15, 3e15, 1]);
  fenwick.update(2, 5);
  assert.equal(fenwick.validate(), true);
  (fenwick as unknown as { _tree: number[] })._tree[2] += 1;
  assert.equal(typeof fenwick.validate(), "string");

  const segment = new SegmentTree<number>([3e15, 3e15, 1]);
  segment.rangeUpdate(0, 3, 2);
  assert.equal(segment.validate(), true);
  (segment as unknown as { _tree: number[] })._tree[1] += 1;
  assert.equal(typeof segment.validate(), "string");
});

/* ---- Phase 6 part 17 audit (2026-12-08): failing tests that pin confirmed bugs ---- */

test("BUG: deleting one of many identical intervals by value scans every duplicate (quadratic churn)", () => {
  const count = 20_000;
  const run = (make: () => IntervalIndex<number>, duplicate: boolean): number => {
    let best = Number.POSITIVE_INFINITY;
    for (let attempt = 0; attempt < 3; attempt++) {
      const index = make();
      for (let value = 0; value < count; value++) {
        index.insert(duplicate ? { lo: 0, hi: 2 } : { lo: 0, hi: 1 + value / count }, value);
      }
      const start = performance.now();
      for (let value = count - 1; value >= 0; value--) {
        index.delete(duplicate ? { lo: 0, hi: 2 } : { lo: 0, hi: 1 + value / count }, value);
      }
      best = Math.min(best, performance.now() - start);
      assert.equal(index.size, 0);
    }
    return best;
  };
  const coordinates = [0, 2, ...Array.from({ length: count }, (_value, index) => 1 + index / count)];
  for (const [name, make] of [
    ["IntervalTree", () => new IntervalTree<number>()],
    ["AugmentedIntervalTree", () => new AugmentedIntervalTree<number>({ seed: 5 })],
    ["IntervalSegmentTree", () => new IntervalSegmentTree<number>(coordinates)],
  ] as Array<[string, () => IntervalIndex<number>]>) {
    const distinct = run(make, false);
    const duplicates = run(make, true);
    assert.ok(
      duplicates < 5 * distinct + 25,
      `${name}: deleting ${count} duplicates took ${duplicates.toFixed(1)} ms vs ${distinct.toFixed(1)} ms for distinct intervals`,
    );
  }
});

test("BUG: centered IntervalTree rebuild re-sorts the endpoints at every level (O(n log^2 n) build)", () => {
  const random = seeded(0xce17);
  const count = 4096;
  const tree = new IntervalTree<number>();
  for (let value = 0; value < count; value++) {
    const lo = random() * 1000;
    tree.insert({ lo, hi: lo + random() * 5 }, value);
  }
  const original = Array.prototype.sort;
  let sorted = 0;
  Array.prototype.sort = function (this: unknown[], compare?: (a: unknown, b: unknown) => number) {
    sorted += this.length;
    return original.call(this, compare);
  } as typeof Array.prototype.sort;
  try {
    assert.deepEqual(tree.stab(-1), []);
  } finally {
    Array.prototype.sort = original;
  }
  assert.ok(sorted <= 6 * count, `rebuild sorted ${sorted} elements for ${count} intervals`);
  assert.equal(tree.validate(), true);
});

test("BUG: centered IntervalTree.validate misses an interval dropped from one node list", () => {
  const tree = new IntervalTree<string>();
  tree.insert({ lo: 0, hi: 10 }, "a");
  tree.insert({ lo: 1, hi: 9 }, "b");
  tree.insert({ lo: 2, hi: 8 }, "c");
  assert.deepEqual(tree.stab(5), ["a", "b", "c"]);
  type Node = { byLo: unknown[]; byHi: unknown[] };
  const root = (tree as unknown as { _root: Node })._root;
  root.byHi[0] = root.byHi[1];
  assert.equal(typeof tree.validate(), "string", "byHi duplicates one interval and loses another");

  const missing = new IntervalTree<string>();
  missing.insert({ lo: 0, hi: 10 }, "a");
  missing.insert({ lo: 1, hi: 9 }, "b");
  missing.stab(5);
  const node = (missing as unknown as { _root: Node })._root;
  node.byLo.pop();
  node.byHi.pop();
  assert.equal(typeof missing.validate(), "string", "an active interval is missing from the tree");
});

test("BUG: FenwickTree.query returns NaN for a finite range when another element is not finite", () => {
  // A Fenwick range is prefix(hi) - prefix(lo); non-finite elements are not group elements, so the
  // default numeric group must reject them instead of answering NaN.
  assert.throws(() => new FenwickTree<number>([Number.POSITIVE_INFINITY, 1]), TypeError);
  assert.throws(() => new FenwickTree<number>([1, Number.NaN]), TypeError);
  assert.throws(() => new FenwickTree<number>(["a" as unknown as number, 1]), TypeError);
  const tree = new FenwickTree<number>([1, 2]);
  assert.throws(() => tree.update(0, Number.NEGATIVE_INFINITY), TypeError);
  assert.throws(() => tree.update(0, Number.NaN), TypeError);
  const huge = new FenwickTree<number>([Number.MAX_VALUE, 1]);
  assert.throws(() => huge.update(0, Number.MAX_VALUE), RangeError);
  assert.deepEqual(huge.toArray(), [Number.MAX_VALUE, 1]);
  assert.equal(huge.prefix(1), Number.MAX_VALUE);
  assert.deepEqual(tree.toArray(), [1, 2]);
  assert.equal(tree.query(1, 2), 2);
  assert.equal(tree.validate(), true);
});

test("BUG: default numeric SparseTable and SegmentTree silently coerce non-number values", () => {
  assert.throws(() => new SparseTable<number>(["b", 1, "a"] as unknown as number[]), TypeError);
  assert.throws(() => new SegmentTree<number>(["a", "b"] as unknown as number[]), TypeError);
  const segment = new SegmentTree<number>([1, 2]);
  assert.throws(() => segment.update(0, "x" as unknown as number), TypeError);
  assert.throws(() => segment.rangeUpdate(0, 2, "x" as unknown as number), TypeError);
  assert.deepEqual(segment.toArray(), [1, 2]);
  assert.equal(segment.query(0, 2), 3);
});

test("BUG: a build that throws part-way leaves RMQ, SparseTable, SegmentTree, and FenwickTree corrupt", () => {
  const strict = (a: number, b: number): number => {
    if (Number.isNaN(a) || Number.isNaN(b)) {
      throw new TypeError("NaN");
    }
    return a + b;
  };
  const rmq = new RangeMinimumQuery<unknown>([3, 1, 2]);
  assert.throws(() => rmq.build([1, {}, 2, 3]), TypeError);
  const sparse = new SparseTable<number>((a, b) => Math.min(strict(a, 0), strict(b, 0)), {
    identity: Number.POSITIVE_INFINITY,
  });
  sparse.build([3, 1, 2]);
  assert.throws(() => sparse.build([1, Number.NaN, 2, 3]), TypeError);
  const segment = new SegmentTree<number>(strict, { identity: 0 });
  segment.build([3, 1, 2]);
  assert.throws(() => segment.build([1, Number.NaN, 2, 3]), TypeError);
  const fenwick = new FenwickTree<number>({ add: strict, subtract: (a, b) => a - b, identity: 0 });
  fenwick.build([3, 1, 2]);
  assert.throws(() => fenwick.build([1, Number.NaN, 2, 3]), TypeError);

  assert.equal(rmq.query(0, 3), 1);
  assert.equal(rmq.validate(), true);
  assert.equal(sparse.query(0, 3), 1);
  assert.equal(sparse.validate(), true);
  assert.equal(segment.query(0, 3), 6);
  assert.equal(segment.validate(), true);
  assert.equal(fenwick.query(0, 3), 6);
  assert.equal(fenwick.validate(), true);
});

test("BUG: SparseTable and RMQ validate accept a table with missing levels", () => {
  const values = [5, 3, 8, 1, 9, 2, 7, 4];
  const sparse = new SparseTable<number>(values);
  (sparse as unknown as { _levels: unknown[] })._levels.pop();
  assert.equal(typeof sparse.validate(), "string");
  const rmq = new RangeMinimumQuery<number>(values);
  (rmq as unknown as { _levels: unknown[] })._levels.pop();
  assert.equal(typeof rmq.validate(), "string");
});

test("BUG: IntervalSegmentTree.deserialize throws RangeError for an internally inconsistent payload", () => {
  const offGrid = { type: "IntervalSegmentTree", version: 1, coordinates: [0, 1], entries: [[0, 5, "a"]] };
  assert.throws(() => IntervalSegmentTree.deserialize(offGrid), TypeError);
  assert.throws(() => IntervalSegmentTree.deserialize(JSON.stringify(offGrid)), TypeError);
  const noCoordinates = { type: "IntervalSegmentTree", version: 1, coordinates: [], entries: [] };
  assert.throws(() => IntervalSegmentTree.deserialize(noCoordinates), TypeError);
  assert.throws(() => IntervalSegmentTree.deserialize(offGrid, { coordinates: [0, 1] }), TypeError);
});

test("BUG: AugmentedIntervalTree is a treap, so its O(log n) height is only expected, not worst case", () => {
  // Doc 17 gives AugmentedIntervalTree bare O(log n) insert/delete bounds, which are worst case.
  type Node = { left: Node | null; right: Node | null } | null;
  const height = (node: Node): number =>
    node === null ? 0 : 1 + Math.max(height(node.left), height(node.right));
  for (const seed of [1, 2, 3]) {
    const tree = new AugmentedIntervalTree<number>({ seed });
    const count = 10_000;
    for (let value = 0; value < count; value++) {
      tree.insert({ lo: value, hi: value + 1 }, value);
    }
    for (let value = 0; value < count; value += 3) {
      tree.delete({ lo: value, hi: value + 1 }, value);
    }
    const size = tree.size;
    const bound = 1.4405 * Math.log2(size + 2) - 0.3277;
    const actual = height((tree as unknown as { _root: Node })._root);
    assert.ok(actual <= bound, `seed ${seed}: height ${actual} exceeds the AVL bound ${bound.toFixed(1)}`);
    assert.equal(tree.validate(), true);
  }
});

test("BUG: RangeTree delete matches values with SameValueZero, so a stored NaN can be deleted", () => {
  const tree = new RangeTree<number>();
  tree.insert(1, Number.NaN);
  tree.insert(1, 7);
  tree.insert(1, Number.NaN);
  assert.equal(tree.delete(1, Number.NaN), true);
  assert.equal(tree.validate(), true);
  assert.equal(tree.size, 2);
  assert.ok(Number.isNaN(tree.toArray()[1] as number), "the later NaN stays");
  assert.equal(tree.delete(1, Number.NaN), true);
  assert.equal(tree.delete(1, Number.NaN), false);
  assert.deepEqual(tree.toArray(), [7]);
  const zero = new RangeTree<number>([[0, -0]]);
  assert.equal(zero.delete(-0, 0), true);
  assert.equal(zero.size, 0);
});

test("BUG: RangeTree delete does not scan the entries sharing its key", () => {
  const count = 10_000;
  const tree = new RangeTree<number>();
  for (let value = 0; value < count; value++) {
    tree.insert(5, value);
  }
  const target = tree as unknown as { sorted: unknown[] };
  let reads = 0;
  target.sorted = new Proxy(target.sorted, {
    get(array, property, receiver) {
      if (typeof property === "string" && /^\d+$/.test(property)) {
        reads++;
      }
      return Reflect.get(array, property, receiver);
    },
  });
  // The last-inserted duplicate sits at the end of the key group: the old delete walked all of it.
  assert.equal(tree.delete(5, count - 1), true);
  assert.ok(reads < 100, `delete read ${reads} sorted slots among ${count} duplicates of its key`);
  assert.equal(tree.delete(5, -1), false);
  assert.ok(reads < 100, `a missing value read ${reads} sorted slots`);
  assert.equal(tree.size, count - 1);
  assert.equal(tree.validate(), true);
});

test("RangeTree deletion index keeps earliest-first semantics against a model", () => {
  const random = seeded(0x5a3e);
  const tree = new RangeTree<string>();
  const model: Array<{ key: number; value: string; seq: number }> = [];
  let seq = 0;
  for (let step = 0; step < 3000; step++) {
    const key = randomInt(random, 0, 5) - (random() < 0.1 ? 0.5 : 0);
    const value = `v${randomInt(random, 0, 4)}`;
    if (random() < 0.55) {
      tree.insert(key, value);
      model.push({ key, value, seq: seq++ });
    } else {
      const byValue = random() < 0.5;
      const index = model.findIndex(
        (item) => item.key === key && (!byValue || item.value === value),
      );
      assert.equal(tree.delete(key, byValue ? value : undefined), index >= 0);
      if (index >= 0) {
        model.splice(index, 1);
      }
    }
    if (step % 250 === 0) {
      assert.equal(tree.validate(), true);
    }
  }
  const expected = [...model]
    .sort((a, b) => a.key - b.key || a.seq - b.seq)
    .map((item) => item.value);
  assert.deepEqual(tree.toArray(), expected);
  assert.equal(tree.validate(), true);
  const restored = RangeTree.deserialize<string>(tree.serialize());
  assert.deepEqual(restored.toArray(), expected);
  assert.equal(restored.validate(), true);
});

test("RangeTree validate detects a corrupted deletion index", () => {
  const tree = new RangeTree<string>([[1, "a"], [1, "b"], [2, "c"]]);
  assert.equal(tree.validate(), true);
  (tree as unknown as { byKey: Map<number, unknown> }).byKey.delete(2);
  assert.equal(typeof tree.validate(), "string");

  const order = new RangeTree<string>([[1, "a"], [1, "b"]]);
  const bucket = (order as unknown as {
    byKey: Map<number, { head: { entry: unknown }; tail: { entry: unknown } }>;
  }).byKey.get(1);
  assert.ok(bucket !== undefined);
  if (bucket !== undefined) {
    const first = bucket.head.entry;
    bucket.head.entry = bucket.tail.entry;
    bucket.tail.entry = first;
  }
  assert.equal(typeof order.validate(), "string");
});
