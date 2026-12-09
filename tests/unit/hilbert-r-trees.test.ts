import test from "node:test";
import assert from "node:assert/strict";

import { HilbertRTree } from "../../src/index.ts";
import type {
  Bounds,
  HilbertRTreeOptions,
  Point,
} from "../../src/index.ts";

interface ModelEntry {
  bounds: Bounds;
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

function box(min: Point, max: Point): Bounds {
  return { min: [...min], max: [...max] };
}

function sameBounds(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.min[axis] as number) !== (b.min[axis] as number) ||
      (a.max[axis] as number) !== (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function intersects(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.max[axis] as number) < (b.min[axis] as number) ||
      (a.min[axis] as number) > (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function boxDistance(point: Point, bounds: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const coordinate = point[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const gap =
      coordinate < min
        ? min - coordinate
        : coordinate > max
          ? coordinate - max
          : 0;
    sum += gap * gap;
  }
  return Math.sqrt(sum);
}

function sortedByDistance(
  entries: readonly ModelEntry[],
  point: Point,
): Array<{ value: string; distance: number; seq: number }> {
  return entries
    .map((entry) => ({
      value: entry.value,
      distance: boxDistance(point, entry.bounds),
      seq: entry.seq,
    }))
    .sort((a, b) => a.distance - b.distance || a.seq - b.seq);
}

function assertQueryParity(
  tree: HilbertRTree<string>,
  model: readonly ModelEntry[],
  queries: readonly Bounds[],
  points: readonly Point[],
  label: string,
): void {
  const live = model.filter((entry) => entry.active);
  assert.equal(tree.size, live.length, `${label}: size`);
  assert.deepEqual(
    tree.toArray(),
    live.map((entry) => entry.value),
    `${label}: insertion order`,
  );
  assert.deepEqual([...tree], tree.toArray(), `${label}: iterator`);

  for (const query of queries) {
    assert.deepEqual(
      tree.search(query),
      live
        .filter((entry) => intersects(entry.bounds, query))
        .sort((a, b) => a.seq - b.seq)
        .map((entry) => entry.value),
      `${label}: search ${JSON.stringify(query)}`,
    );
  }

  for (const point of points) {
    const expected = sortedByDistance(live, point);
    for (const k of [0, 1, 3, 100]) {
      assert.deepEqual(
        tree.nearest(point, k),
        expected
          .slice(0, k)
          .map(({ value, distance }) => ({ value, distance })),
        `${label}: nearest ${JSON.stringify(point)} k=${k}`,
      );
    }
    for (const radius of [0, 1.5, 4]) {
      assert.deepEqual(
        tree.range(point, radius),
        expected
          .filter((candidate) => candidate.distance <= radius)
          .map(({ value, distance }) => ({ value, distance })),
        `${label}: range ${JSON.stringify(point)} r=${radius}`,
      );
    }
  }
  assert.equal(tree.validate(), true, `${label}: validate`);
}

test("HilbertRTree implements the shared spatial-index contract", () => {
  const tree = new HilbertRTree<string>({ dimensions: 2 });
  assert.equal(tree.dimensions, 2);
  assert.equal(tree.maxEntries, 8);
  assert.equal(tree.minEntries, 4);
  assert.equal(tree.height, 0);
  assert.equal(tree.size, 0);
  assert.equal(tree.isEmpty(), true);
  assert.deepEqual(tree.toArray(), []);
  assert.deepEqual(tree.nearest([0, 0]), []);
  assert.deepEqual(tree.range([0, 0], 1), []);
  assert.deepEqual(tree.search({ min: [-1, -1], max: [1, 1] }), []);
  assert.equal(tree.validate(), true);

  const entries: Array<[Bounds, string]> = [
    [box([0, 0], [2, 2]), "a"],
    [box([5, 5], [7, 7]), "b"],
    [box([1, 1], [3, 3]), "c"],
    [box([0, 0], [2, 2]), "d"],
  ];
  for (const [bounds, value] of entries) {
    tree.insert(bounds, value);
  }
  assert.equal(tree.size, entries.length);
  assert.equal(tree.height, 1);
  assert.deepEqual(
    tree.toArray(),
    entries.map(([, value]) => value),
  );
  assert.deepEqual(tree.search({ min: [1, 1], max: [6, 6] }), [
    "a",
    "b",
    "c",
    "d",
  ]);
  assert.deepEqual(tree.search({ min: [8, 8], max: [9, 9] }), []);
  assert.deepEqual(
    tree.nearest([8, 8]).map((result) => result.value),
    ["b"],
  );
  assert.equal(tree.nearest([8, 8])[0]?.distance, Math.SQRT2);
  assert.deepEqual(
    tree.nearest([0, 0], 3).map((result) => result.value),
    ["a", "d", "c"],
  );
  assert.deepEqual(
    tree.range([0, 0], 0).map((result) => result.value),
    ["a", "d"],
  );
  assert.equal(tree.validate(), true);

  assert.equal(tree.delete(box([0, 0], [2, 2]), "missing"), false);
  assert.equal(tree.delete(box([0, 0], [2, 2]), "a"), true);
  assert.equal(tree.delete(box([0, 0], [2, 2])), true);
  assert.equal(tree.delete(box([0, 0], [2, 2])), false);
  assert.equal(tree.size, 2);
  assert.deepEqual(tree.toArray(), ["b", "c"]);
  assert.equal(tree.validate(), true);

  tree.clear();
  assert.equal(tree.size, 0);
  assert.equal(tree.height, 0);
  assert.deepEqual(tree.search({ min: [0, 0], max: [10, 10] }), []);
  assert.equal(tree.validate(), true);
});

test("HilbertRTree validates options, bounds, values, and query arguments", () => {
  assert.throws(() => new HilbertRTree({} as HilbertRTreeOptions), TypeError);
  assert.throws(() => new HilbertRTree({ dimensions: 0 }), RangeError);
  assert.throws(() => new HilbertRTree({ dimensions: 1.5 }), TypeError);
  assert.throws(
    () => new HilbertRTree({ dimensions: 2, maxEntries: 1 }),
    RangeError,
  );
  assert.throws(
    () => new HilbertRTree({ dimensions: 2, maxEntries: 2.5 }),
    TypeError,
  );
  assert.throws(
    () => new HilbertRTree({ dimensions: 2, maxEntries: 8, minEntries: 0 }),
    RangeError,
  );
  assert.throws(
    () => new HilbertRTree({ dimensions: 2, maxEntries: 8, minEntries: 5 }),
    RangeError,
  );
  assert.throws(
    () => new HilbertRTree({ dimensions: 2, minEntries: 1.5 }),
    TypeError,
  );

  const tree = new HilbertRTree<string>({ dimensions: 2 });
  assert.throws(() => tree.insert(box([1, 0], [0, 1]), "reversed"), RangeError);
  assert.throws(
    () => tree.insert(box([0, 0], [1, 1]), undefined as never),
    TypeError,
  );
  assert.throws(
    () => tree.insert({ min: [0, 0, 0], max: [1, 1, 1] }, "wrong dimensions"),
    RangeError,
  );
  assert.throws(
    () => tree.insert(box([Number.NaN, 0], [1, 1]), "nan"),
    TypeError,
  );
  assert.throws(() => tree.delete(box([1, 0], [0, 1])), RangeError);
  assert.throws(() => tree.search(box([2, 2], [1, 1])), RangeError);
  assert.throws(() => tree.nearest([0, 0], -1), RangeError);
  assert.throws(() => tree.nearest([0, 0], 1.5), TypeError);
  assert.throws(() => tree.nearest([0, 0, 0]), RangeError);
  assert.throws(() => tree.range([0, 0], -1), RangeError);
  assert.throws(
    () => tree.range([0, 0], Number.POSITIVE_INFINITY),
    TypeError,
  );

  tree.insert(box([1, 1], [1, 1]), "point");
  assert.deepEqual(tree.search(box([1, 1], [1, 1])), ["point"]);
  assert.equal(tree.validate(), true);
});

test("HilbertRTree nearest and range use box distance with deterministic ties", () => {
  const tree = new HilbertRTree<string>({ dimensions: 2, maxEntries: 3 });
  tree.insert(box([1, 0], [2, 1]), "right");
  tree.insert(box([0, 1], [1, 2]), "up");
  tree.insert(box([-2, 0], [-1, 1]), "left");
  tree.insert(box([5, 5], [6, 6]), "far");
  assert.deepEqual(
    tree.nearest([0, 0], 4).map((result) => result.value),
    ["right", "up", "left", "far"],
  );
  assert.deepEqual(
    tree.nearest([0, 0], 4).map((result) => result.distance),
    [1, 1, 1, Math.sqrt(50)],
  );
  assert.deepEqual(
    tree.range([0, 0], 1).map((result) => ({
      value: result.value,
      distance: result.distance,
    })),
    [
      { value: "right", distance: 1 },
      { value: "up", distance: 1 },
      { value: "left", distance: 1 },
    ],
  );
});

test("HilbertRTree splits across capacities and keeps exact LHV values", () => {
  for (const maxEntries of [2, 3, 4, 5, 8]) {
    const tree = new HilbertRTree<string>({ dimensions: 2, maxEntries });
    assert.equal(tree.minEntries, Math.ceil(maxEntries / 2));
    for (let index = 0; index < 120; index++) {
      const x = index % 12;
      const y = Math.floor(index / 12);
      tree.insert(
        box([x * 3, y * 3], [x * 3 + (index % 5), y * 3 + 1]),
        `v${index}`,
      );
    }
    assert.equal(tree.size, 120);
    assert.equal(tree.validate(), true);
    assert.ok(tree.height >= 2);
    assert.deepEqual(
      tree.toArray(),
      Array.from({ length: 120 }, (_value, index) => `v${index}`),
    );
  }
});

test("HilbertRTree stays balanced under monotonic insertion in both directions", () => {
  for (const maxEntries of [2, 3, 4, 8]) {
    for (const increasing of [true, false]) {
      const tree = new HilbertRTree<number>({ dimensions: 1, maxEntries });
      const count = 2_000;
      for (let index = 0; index < count; index++) {
        const coordinate = increasing ? index : count - 1 - index;
        tree.insert({ min: [coordinate], max: [coordinate] }, coordinate);
      }
      assert.equal(tree.size, count);
      assert.equal(tree.validate(), true);
      assert.ok(
        tree.height <= 4 * Math.ceil(Math.log2(count)),
        `${maxEntries} entries, increasing=${increasing}: height ${tree.height}`,
      );
    }
  }
});

test("HilbertRTree matches a linear model over randomized operations", () => {
  for (const dimensions of [2, 3]) {
    for (const maxEntries of [2, 3, 4, 8]) {
      const random = seeded(0x23_0000 + dimensions * 97 + maxEntries * 13);
      const tree = new HilbertRTree<string>({ dimensions, maxEntries });
      const model: ModelEntry[] = [];
      const label = `${dimensions}D/B=${maxEntries}`;

      for (let step = 0; step < 320; step++) {
        const choice = random();
        if (choice < 0.64) {
          const min = Array.from({ length: dimensions }, () =>
            Math.floor(random() * 12),
          );
          const max = min.map(
            (coordinate) => coordinate + Math.floor(random() * 4),
          );
          const bounds = box(min, max);
          const value = `v${step}`;
          tree.insert(bounds, value);
          model.push({ bounds, value, seq: step, active: true });
        } else if (choice < 0.88) {
          const live = model.filter((entry) => entry.active);
          if (live.length > 0) {
            const target = live[
              Math.floor(random() * live.length)
            ] as ModelEntry;
            const useValue = random() < 0.5;
            const victim = model.find(
              (entry) =>
                entry.active &&
                sameBounds(entry.bounds, target.bounds) &&
                (!useValue || entry.value === target.value),
            );
            assert.equal(
              tree.delete(
                target.bounds,
                useValue ? target.value : undefined,
              ),
              victim !== undefined,
              `${label} step ${step}: delete`,
            );
            if (victim !== undefined) {
              victim.active = false;
            }
          }
        }

        assert.equal(tree.validate(), true, `${label} step ${step}: validate`);

        if (step % 25 === 0) {
          const queries: Bounds[] = [];
          const points: Point[] = [];
          for (let query = 0; query < 4; query++) {
            const min = Array.from({ length: dimensions }, () =>
              Math.floor(random() * 12),
            );
            queries.push(
              box(
                min,
                min.map(
                  (coordinate) => coordinate + Math.floor(random() * 6),
                ),
              ),
            );
            points.push(
              Array.from({ length: dimensions }, () => random() * 14 - 1),
            );
          }
          assertQueryParity(
            tree,
            model,
            queries,
            points,
            `${label} step ${step}`,
          );
        }
      }
      assertQueryParity(
        tree,
        model,
        [
          box(
            new Array<number>(dimensions).fill(0),
            new Array<number>(dimensions).fill(12),
          ),
        ],
        [
          new Array<number>(dimensions).fill(0),
          new Array<number>(dimensions).fill(6),
        ],
        `${label} final`,
      );
    }
  }
});

test("HilbertRTree bulkLoad packs a valid tree and remains dynamic", () => {
  const random = seeded(0x23_1000);
  const entries: Array<[Bounds, string]> = [];
  const model: ModelEntry[] = [];
  for (let index = 0; index < 300; index++) {
    const min = [
      Math.floor(random() * 40),
      Math.floor(random() * 40),
      Math.floor(random() * 40),
    ];
    const bounds = box(
      min,
      min.map((coordinate) => coordinate + Math.floor(random() * 5)),
    );
    entries.push([bounds, `v${index}`]);
    model.push({
      bounds,
      value: `v${index}`,
      seq: index,
      active: true,
    });
  }

  const tree = new HilbertRTree<string>({ dimensions: 3, maxEntries: 6 });
  tree.bulkLoad(entries);
  assert.equal(tree.size, entries.length);
  assert.deepEqual(
    tree.toArray(),
    entries.map(([, value]) => value),
  );
  assert.equal(tree.validate(), true);
  const query = {
    min: [0, 0, 0],
    max: [20, 20, 20],
  };
  assert.deepEqual(
    tree.search(query),
    model
      .filter((entry) => intersects(entry.bounds, query))
      .map((entry) => entry.value),
  );
  assert.deepEqual(
    tree.nearest([20, 20, 20], 10),
    sortedByDistance(model, [20, 20, 20])
      .slice(0, 10)
      .map(({ value, distance }) => ({ value, distance })),
  );

  tree.insert(box([100, 100, 100], [101, 101, 101]), "late");
  assert.equal(tree.delete(box([100, 100, 100], [101, 101, 101])), true);
  assert.equal(tree.delete(model[0]!.bounds, model[0]!.value), true);
  model[0]!.active = false;
  assert.equal(tree.validate(), true);
  assert.deepEqual(
    tree.toArray(),
    model.filter((entry) => entry.active).map((entry) => entry.value),
  );

  const alias = new HilbertRTree<string>({ dimensions: 3, maxEntries: 6 });
  alias.build(entries);
  assert.deepEqual(alias.toArray(), entries.map(([, value]) => value));
  assert.equal(alias.validate(), true);

  const atomic = new HilbertRTree<string>({ dimensions: 2 });
  atomic.insert(box([0, 0], [1, 1]), "before");
  assert.throws(
    () =>
      atomic.bulkLoad([
        [box([0, 0], [1, 1]), "ok"],
        [box([2, 2], [1, 1]), "reversed"],
      ]),
    RangeError,
  );
  assert.equal(atomic.size, 1);
  assert.deepEqual(atomic.toArray(), ["before"]);
  assert.throws(
    () => atomic.bulkLoad([[[0, 0], "not a pair"] as never]),
    TypeError,
  );
  atomic.bulkLoad([]);
  assert.equal(atomic.size, 0);
  assert.equal(atomic.height, 0);
  assert.equal(atomic.validate(), true);
});

test("HilbertRTree serialization round-trips and validates payloads", () => {
  const tree = new HilbertRTree<string>({
    dimensions: 2,
    maxEntries: 5,
    minEntries: 2,
  });
  tree.insert(box([0, 0], [2, 2]), "a");
  tree.insert(box([5, 5], [7, 7]), "b");
  tree.insert(box([1, 1], [3, 3]), "c");

  const json = tree.serialize();
  const record = JSON.parse(json) as Record<string, unknown>;
  assert.equal(record.type, "HilbertRTree");
  assert.equal(record.version, 1);
  assert.equal(record.dimensions, 2);
  assert.equal(record.maxEntries, 5);
  assert.equal(record.minEntries, 2);
  assert.deepEqual(record.entries, [
    [{ min: [0, 0], max: [2, 2] }, "a"],
    [{ min: [5, 5], max: [7, 7] }, "b"],
    [{ min: [1, 1], max: [3, 3] }, "c"],
  ]);

  const restored = HilbertRTree.deserialize<string>(json);
  assert.equal(restored.size, tree.size);
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.maxEntries, 5);
  assert.equal(restored.minEntries, 2);
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.search({ min: [0, 0], max: [6, 6] }), [
    "a",
    "b",
    "c",
  ]);
  assert.deepEqual(restored.nearest([8, 8], 1), tree.nearest([8, 8], 1));

  const overridden = HilbertRTree.deserialize<string>(json, { maxEntries: 3 });
  assert.equal(overridden.maxEntries, 3);
  assert.equal(overridden.minEntries, 2);
  assert.deepEqual(overridden.toArray(), tree.toArray());
  assert.equal(overridden.validate(), true);

  assert.throws(
    () => HilbertRTree.deserialize<string>(json, { dimensions: 3 }),
    TypeError,
  );
  assert.throws(() => HilbertRTree.deserialize<string>("{"), TypeError);
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "RTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        split: "quadratic",
        entries: [],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "HilbertRTree",
        version: 9,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        entries: [],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "HilbertRTree",
        version: 1,
        dimensions: 2,
        maxEntries: 1,
        minEntries: 1,
        entries: [],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "HilbertRTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 5,
        entries: [],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "HilbertRTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        entries: [[{ min: [2, 2], max: [1, 1] }, "bad"]],
      }),
    TypeError,
  );
  assert.throws(
    () =>
      HilbertRTree.deserialize<string>({
        type: "HilbertRTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        entries: [[{ min: [0, 0], max: [1, 1] }]],
      }),
    TypeError,
  );
});

test("HilbertRTree validate reports deliberate structural corruption", () => {
  const tree = new HilbertRTree<string>({
    dimensions: 2,
    maxEntries: 3,
    minEntries: 1,
  });
  for (let index = 0; index < 20; index++) {
    tree.insert(
      box([index * 2, index * 2], [index * 2 + 1, index * 2 + 1]),
      `v${index}`,
    );
  }
  assert.equal(tree.validate(), true);

  const root = (
    tree as unknown as {
      root: {
        bounds: { min: number[]; max: number[] };
        level: number;
        lhv: bigint;
        children: Array<{
          bounds: { min: number[]; max: number[] };
          lhv: bigint;
          children: Array<{ bounds: { min: number[]; max: number[] } }>;
        }>;
      };
    }
  ).root;
  assert.ok(root.children.length > 0);

  const rootLevel = root.level;
  root.level = rootLevel + 1;
  assert.equal(typeof tree.validate(), "string");
  root.level = rootLevel;
  assert.equal(tree.validate(), true);

  const originalLhv = root.lhv;
  root.lhv = originalLhv + 1n;
  assert.equal(typeof tree.validate(), "string");
  root.lhv = originalLhv;
  assert.equal(tree.validate(), true);

  const child = root.children[0];
  assert.ok(child);
  child.bounds.min[0] = -100;
  assert.equal(typeof tree.validate(), "string");
  child.bounds.min[0] = 0;
  assert.equal(tree.validate(), true);

  const detached = new HilbertRTree<string>({
    dimensions: 2,
    maxEntries: 3,
    minEntries: 1,
  });
  detached.insert(box([0, 0], [1, 1]), "a");
  detached.insert(box([5, 5], [6, 6]), "b");
  const detachedRoot = (
    detached as unknown as {
      root: { entries: Array<{ active: boolean }> };
    }
  ).root;
  detachedRoot.entries.pop();
  assert.equal(typeof detached.validate(), "string");
});

test("BUG: HilbertRTree delete reinserts every record of a dissolved subtree", () => {
  // CondenseTree must reinsert the children of an eliminated internal node as subtrees at their
  // own level. Flattening the subtree to records made one deletion touch tens of thousands of
  // record boxes (Θ(subtree · log n) work) on a 4000-entry tree.
  const boxes = Array.from({ length: 4000 }, (_, index) => box([index, 0], [index + 1, 1]));
  const tree = new HilbertRTree<number>({ dimensions: 2, maxEntries: 8 });
  boxes.forEach((bounds, index) => tree.insert(bounds, index));
  let reads = 0;
  const records = (tree as unknown as { entries: Array<{ bounds: Bounds }> }).entries;
  for (const record of records) {
    let bounds = record.bounds;
    Object.defineProperty(record, "bounds", {
      get() {
        reads++;
        return bounds;
      },
      set(next: Bounds) {
        bounds = next;
      },
      configurable: true,
    });
  }
  let worst = 0;
  for (let index = 0; index < boxes.length / 2; index++) {
    reads = 0;
    assert.equal(tree.delete(boxes[index] as Bounds, index), true);
    worst = Math.max(worst, reads);
  }
  assert.equal(tree.validate(), true);
  assert.ok(worst < 2000, `${worst} record reads in one delete`);
});

test("BUG: HilbertRTree validate accepts records out of insertion order", () => {
  const tree = new HilbertRTree<number>({ dimensions: 2, maxEntries: 4 });
  for (let index = 0; index < 20; index++) {
    tree.insert(box([index, 0], [index + 1, 1]), index);
  }
  const records = (tree as unknown as { entries: Array<{ seq: number }> }).entries;
  [records[3], records[4]] = [records[4] as { seq: number }, records[3] as { seq: number }];
  assert.notEqual(tree.validate(), true);
  [records[3], records[4]] = [records[4] as { seq: number }, records[3] as { seq: number }];
  assert.equal(tree.validate(), true);
  (records[4] as { seq: number }).seq = (records[3] as { seq: number }).seq;
  assert.notEqual(tree.validate(), true);
});

interface HilbertInternals {
  root: HilbertInternalNode | null;
  entries: Array<{ bounds: Bounds; hilbert: bigint; active: boolean }>;
  frame: { lo: number[]; hi: number[] } | null;
  outside: number;
}
interface HilbertInternalNode {
  leaf: boolean;
  bounds: Bounds;
  children: HilbertInternalNode[];
}

function hilbertInternals<T>(tree: HilbertRTree<T>): HilbertInternals {
  return tree as unknown as HilbertInternals;
}

/** Sum of leaf MBR areas divided by the area of the data square of side `scale`. */
function relativeLeafArea<T>(tree: HilbertRTree<T>, scale: number): number {
  let area = 0;
  const stack: HilbertInternalNode[] = [];
  const root = hilbertInternals(tree).root;
  if (root !== null) {
    stack.push(root);
  }
  while (stack.length > 0) {
    const node = stack.pop() as HilbertInternalNode;
    if (node.leaf) {
      area +=
        ((node.bounds.max[0] as number) - (node.bounds.min[0] as number)) *
        ((node.bounds.max[1] as number) - (node.bounds.min[1] as number));
    } else {
      stack.push(...node.children);
    }
  }
  return area / (scale * scale);
}

function squareBoxes(n: number, scale: number, offset: number, seed: number): Array<[Bounds, number]> {
  const random = seeded(seed);
  return Array.from({ length: n }, (_, index) => {
    const x = random();
    const y = random();
    const w = random() * 0.002;
    const h = random() * 0.002;
    return [
      box([offset + x * scale, offset + y * scale], [offset + (x + w) * scale, offset + (y + h) * scale]),
      index,
    ];
  });
}

test("BUG: HilbertRTree keys come from IEEE-754 bit patterns, so offset data packs into huge leaves", () => {
  // Old keys used the top 32 bits of each double: around 1e9 that is a 512-unit grid, and near 1
  // a 2^-20 grid, so data at 1e9 + [0, 1000]² or 1 + [0, 1e-6]² collapsed into a few cells and
  // leaves spanned the whole data set (relative leaf area ≈ 250 and ≈ 800). Keys normalized to
  // the data's extent pack every scale and offset identically.
  for (const [scale, offset] of [
    [1000, 1e9],
    [1e-6, 1],
    [1, 0],
  ] as const) {
    const entries = squareBoxes(4000, scale, offset, 11);
    const packed = new HilbertRTree<number>({ dimensions: 2, maxEntries: 16 });
    packed.bulkLoad(entries);
    assert.equal(packed.validate(), true);
    const packedArea = relativeLeafArea(packed, scale);
    assert.ok(packedArea < 1.5, `bulkLoad scale ${scale} offset ${offset}: leaf area ${packedArea}`);

    const dynamic = new HilbertRTree<number>({ dimensions: 2, maxEntries: 16 });
    for (const [bounds, value] of entries) {
      dynamic.insert(bounds, value);
    }
    assert.equal(dynamic.validate(), true);
    const dynamicArea = relativeLeafArea(dynamic, scale);
    assert.ok(dynamicArea < 1.5, `insert scale ${scale} offset ${offset}: leaf area ${dynamicArea}`);
  }
  // Translation and scaling leave the packing unchanged.
  const reference = new HilbertRTree<number>({ dimensions: 2, maxEntries: 16 });
  reference.bulkLoad(squareBoxes(4000, 1, 0, 11));
  const shifted = new HilbertRTree<number>({ dimensions: 2, maxEntries: 16 });
  shifted.bulkLoad(squareBoxes(4000, 1000, 1e9, 11));
  assert.ok(
    Math.abs(relativeLeafArea(reference, 1) - relativeLeafArea(shifted, 1000)) < 0.05,
  );
});

test("HilbertRTree key frame: tight after bulkLoad, re-established by amortized rekeying", () => {
  const tree = new HilbertRTree<number>({ dimensions: 2, maxEntries: 8 });
  assert.equal(hilbertInternals(tree).frame, null);
  tree.bulkLoad([
    [box([0, 0], [2, 2]), 0],
    [box([10, 4], [12, 6]), 1],
  ]);
  assert.deepEqual(hilbertInternals(tree).frame, { lo: [1, 1], hi: [11, 5] });
  tree.clear();
  assert.equal(hilbertInternals(tree).frame, null);

  // Ascending inserts leave the frame over and over; rekeys stay amortized and validate holds.
  let rekeys = 0;
  let previous = hilbertInternals(tree).frame;
  const n = 4000;
  for (let index = 0; index < n; index++) {
    tree.insert(box([index, index % 13], [index + 0.5, (index % 13) + 0.5]), index);
    const frame = hilbertInternals(tree).frame;
    if (frame !== previous && previous !== null) {
      rekeys++;
    }
    previous = frame;
    assert.ok(hilbertInternals(tree).outside * 8 < tree.size + 8);
  }
  assert.equal(tree.validate(), true);
  assert.ok(rekeys <= 4 * Math.log2(n), `${rekeys} rekeys`);
  assert.ok(relativeLeafArea(tree, n) < 0.05);
  assert.deepEqual(tree.search(box([100, 0], [101.2, 20])), [100, 101]);

  // Deleting everything drops the frame; the next insert starts a new one.
  for (let index = 0; index < n; index++) {
    assert.equal(tree.delete(box([index, index % 13], [index + 0.5, (index % 13) + 0.5]), index), true);
  }
  assert.equal(hilbertInternals(tree).frame, null);
  tree.insert(box([-5, -5], [-5, -5]), -1);
  assert.deepEqual(hilbertInternals(tree).frame, { lo: [-5, -5], hi: [-5, -5] });
  assert.equal(tree.validate(), true);
});

test("HilbertRTree keys handle degenerate, huge, and subnormal extents and reject NaN", () => {
  // Every center equal: a zero-width frame on both axes.
  const same = new HilbertRTree<number>({ dimensions: 2, maxEntries: 4 });
  same.bulkLoad(Array.from({ length: 30 }, (_, index) => [box([3, 3], [3, 3]), index] as [Bounds, number]));
  assert.equal(same.validate(), true);
  assert.equal(same.search(box([3, 3], [3, 3])).length, 30);
  for (let index = 0; index < 30; index++) {
    same.insert(box([3, 3 + index], [3, 3 + index]), 100 + index);
  }
  assert.equal(same.validate(), true);
  assert.deepEqual(same.search(box([3, 10], [3, 11])), [107, 108]);

  // In one dimension the Hilbert key is the grid cell itself: keys must follow coordinate order.
  const line = new HilbertRTree<number>({ dimensions: 1, maxEntries: 4 });
  const keysOf = (xs: number[]): bigint[] => {
    line.bulkLoad(xs.map((x, index) => [box([x], [x]), index] as [Bounds, number]));
    assert.equal(line.validate(), true);
    return hilbertInternals(line).entries.map((record) => record.hilbert);
  };
  const subnormal = keysOf([0, 5e-324, 1e-323, 2e-323, 1e-322]);
  for (let index = 1; index < subnormal.length; index++) {
    assert.ok((subnormal[index] as bigint) > (subnormal[index - 1] as bigint));
  }
  const huge = keysOf([-Number.MAX_VALUE, -1e300, 0, 1e300, Number.MAX_VALUE]);
  for (let index = 1; index < huge.length; index++) {
    assert.ok((huge[index] as bigint) > (huge[index - 1] as bigint));
  }
  assert.equal(huge[0], 0n);
  assert.equal(huge[4], 2n ** 32n - 1n);
  const offset = keysOf([1e9, 1e9 + 1, 1e9 + 2, 1e9 + 3]);
  assert.equal(new Set(offset).size, 4);

  const wide = new HilbertRTree<string>({ dimensions: 2, maxEntries: 3 });
  wide.insert(box([-Number.MAX_VALUE, 0], [-Number.MAX_VALUE, 0]), "low");
  wide.insert(box([Number.MAX_VALUE, 0], [Number.MAX_VALUE, 0]), "high");
  wide.insert(box([-Number.MAX_VALUE, -1], [Number.MAX_VALUE, 1]), "span");
  wide.insert(box([0, 5e-324], [0, 5e-324]), "tiny");
  assert.equal(wide.validate(), true);
  assert.deepEqual(wide.search(box([0, 0], [0, 0])), ["span"]);
  assert.deepEqual(wide.search(box([-1, 1e-323], [1, 1e-323])), ["span"]);

  const before = wide.toArray();
  assert.throws(() => wide.insert(box([Number.NaN, 0], [1, 1]), "nan"), TypeError);
  assert.throws(() => wide.bulkLoad([[box([0, 0], [1, Number.NaN]), "nan"]]), TypeError);
  assert.throws(() => wide.insert(box([0, 0], [Number.POSITIVE_INFINITY, 1]), "inf"), TypeError);
  assert.deepEqual(wide.toArray(), before);
  assert.equal(wide.validate(), true);
});

test("HilbertRTree deserialization frames the payload and loads payloads without a frame", () => {
  // Payloads carry no key frame (none ever did): the frame is derived from the entries on load.
  const payload = {
    type: "HilbertRTree",
    version: 1,
    dimensions: 2,
    maxEntries: 4,
    minEntries: 2,
    entries: squareBoxes(200, 1000, 1e9, 5).map(([bounds, value]) => [bounds, `v${value}`]),
  };
  const tree = HilbertRTree.deserialize<string>(JSON.stringify(payload));
  assert.equal(tree.validate(), true);
  assert.equal(tree.size, 200);
  assert.equal(hilbertInternals(tree).outside, 0);
  const frame = hilbertInternals(tree).frame;
  assert.ok(frame !== null);
  assert.ok((frame.lo[0] as number) >= 1e9 && (frame.hi[0] as number) <= 1e9 + 1002);
  assert.ok(relativeLeafArea(tree, 1000) < 2);
  const again = HilbertRTree.deserialize<string>(tree.serialize());
  assert.deepEqual(again.toArray(), tree.toArray());
  assert.deepEqual(hilbertInternals(again).frame, frame);
});

test("HilbertRTree validate checks the key frame", () => {
  const tree = new HilbertRTree<number>({ dimensions: 2, maxEntries: 4 });
  tree.bulkLoad(squareBoxes(50, 10, 0, 3));
  assert.equal(tree.validate(), true);
  const frame = hilbertInternals(tree).frame as { lo: number[]; hi: number[] };
  const lo = frame.lo[0] as number;
  frame.lo[0] = Number.NaN;
  assert.equal(typeof tree.validate(), "string");
  frame.lo[0] = lo - 1;
  assert.equal(typeof tree.validate(), "string");
  frame.lo[0] = lo;
  assert.equal(tree.validate(), true);
  hilbertInternals(tree).outside = -1;
  assert.equal(typeof tree.validate(), "string");
  hilbertInternals(tree).outside = 0;
  hilbertInternals(tree).frame = null;
  assert.equal(typeof tree.validate(), "string");
});
