import test from "node:test";
import assert from "node:assert/strict";

import { RStarTree } from "../../src/index.ts";
import type {
  Bounds,
  Point,
  RStarTreeOptions,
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
  tree: RStarTree<string>,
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

test("RStarTree implements the shared spatial-index contract", () => {
  const tree = new RStarTree<string>({ dimensions: 2 });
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

test("RStarTree validates options, bounds, values, and query arguments", () => {
  assert.throws(() => new RStarTree({} as RStarTreeOptions), TypeError);
  assert.throws(() => new RStarTree({ dimensions: 0 }), RangeError);
  assert.throws(() => new RStarTree({ dimensions: 1.5 }), TypeError);
  assert.throws(
    () => new RStarTree({ dimensions: 2, maxEntries: 1 }),
    RangeError,
  );
  assert.throws(
    () => new RStarTree({ dimensions: 2, maxEntries: 2.5 }),
    TypeError,
  );
  assert.throws(
    () => new RStarTree({ dimensions: 2, maxEntries: 8, minEntries: 0 }),
    RangeError,
  );
  assert.throws(
    () => new RStarTree({ dimensions: 2, maxEntries: 8, minEntries: 5 }),
    RangeError,
  );
  assert.throws(
    () => new RStarTree({ dimensions: 2, minEntries: 1.5 }),
    TypeError,
  );

  const tree = new RStarTree<string>({ dimensions: 2 });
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

test("RStarTree nearest and range use box distance with deterministic ties", () => {
  const tree = new RStarTree<string>({ dimensions: 2, maxEntries: 3 });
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

test("RStarTree splits across capacities and applies forced reinsertion", () => {
  let totalReinsertions = 0;
  for (const maxEntries of [2, 3, 4, 5, 8]) {
    const tree = new RStarTree<string>({ dimensions: 2, maxEntries });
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
    const reinsertions = (
      tree as unknown as { _reinsertions: number }
    )._reinsertions;
    totalReinsertions += reinsertions;
  }
  assert.ok(totalReinsertions > 0, "at least one node performs forced reinsertion");
});

test("RStarTree matches a linear model over randomized operations", () => {
  for (const dimensions of [2, 3]) {
    for (const maxEntries of [2, 3, 4, 8]) {
      const random = seeded(0x22_0000 + dimensions * 97 + maxEntries * 13);
      const tree = new RStarTree<string>({ dimensions, maxEntries });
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

test("RStarTree bulkLoad packs a valid tree and remains dynamic", () => {
  const random = seeded(0x22_1000);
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

  const tree = new RStarTree<string>({ dimensions: 3, maxEntries: 6 });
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

  const alias = new RStarTree<string>({ dimensions: 3, maxEntries: 6 });
  alias.build(entries);
  assert.deepEqual(alias.toArray(), entries.map(([, value]) => value));
  assert.equal(alias.validate(), true);

  const atomic = new RStarTree<string>({ dimensions: 2 });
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

test("RStarTree serialization round-trips and validates payloads", () => {
  const tree = new RStarTree<string>({
    dimensions: 2,
    maxEntries: 5,
    minEntries: 2,
  });
  tree.insert(box([0, 0], [2, 2]), "a");
  tree.insert(box([5, 5], [7, 7]), "b");
  tree.insert(box([1, 1], [3, 3]), "c");

  const json = tree.serialize();
  const record = JSON.parse(json) as Record<string, unknown>;
  assert.equal(record.type, "RStarTree");
  assert.equal(record.version, 1);
  assert.equal(record.dimensions, 2);
  assert.equal(record.maxEntries, 5);
  assert.equal(record.minEntries, 2);
  assert.deepEqual(record.entries, [
    [{ min: [0, 0], max: [2, 2] }, "a"],
    [{ min: [5, 5], max: [7, 7] }, "b"],
    [{ min: [1, 1], max: [3, 3] }, "c"],
  ]);

  const restored = RStarTree.deserialize<string>(json);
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

  const overridden = RStarTree.deserialize<string>(json, { maxEntries: 3 });
  assert.equal(overridden.maxEntries, 3);
  assert.equal(overridden.minEntries, 2);
  assert.deepEqual(overridden.toArray(), tree.toArray());
  assert.equal(overridden.validate(), true);

  assert.throws(
    () => RStarTree.deserialize<string>(json, { dimensions: 3 }),
    TypeError,
  );
  assert.throws(() => RStarTree.deserialize<string>("{"), TypeError);
  assert.throws(
    () =>
      RStarTree.deserialize<string>({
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
      RStarTree.deserialize<string>({
        type: "RStarTree",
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
      RStarTree.deserialize<string>({
        type: "RStarTree",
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
      RStarTree.deserialize<string>({
        type: "RStarTree",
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
      RStarTree.deserialize<string>({
        type: "RStarTree",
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
      RStarTree.deserialize<string>({
        type: "RStarTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        entries: [[{ min: [0, 0], max: [1, 1] }]],
      }),
    TypeError,
  );
});

test("RStarTree validate reports deliberate structural corruption", () => {
  const tree = new RStarTree<string>({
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
        children: Array<{
          bounds: { min: number[]; max: number[] };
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

  const child = root.children[0];
  assert.ok(child);
  child.bounds.min[0] = -100;
  assert.equal(typeof tree.validate(), "string");

  const detached = new RStarTree<string>({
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

interface InspectNode {
  leaf: boolean;
  bounds: Bounds;
  entries: unknown[];
  children: InspectNode[];
}

function leafNodes(tree: unknown): InspectNode[] {
  const leaves: InspectNode[] = [];
  const stack: InspectNode[] = [];
  const root = (tree as { root: InspectNode | null }).root;
  if (root !== null) {
    stack.push(root);
  }
  while (stack.length > 0) {
    const node = stack.pop() as InspectNode;
    if (node.leaf) {
      leaves.push(node);
    } else {
      stack.push(...node.children);
    }
  }
  return leaves;
}

function overlappingLeafPairs(tree: unknown): number {
  const leaves = leafNodes(tree);
  let pairs = 0;
  for (let i = 0; i < leaves.length; i++) {
    for (let j = i + 1; j < leaves.length; j++) {
      const a = (leaves[i] as InspectNode).bounds;
      const b = (leaves[j] as InspectNode).bounds;
      let overlap = true;
      for (let axis = 0; axis < a.min.length; axis++) {
        if (
          (a.max[axis] as number) < (b.min[axis] as number) ||
          (b.max[axis] as number) < (a.min[axis] as number)
        ) {
          overlap = false;
        }
      }
      if (overlap) {
        pairs++;
      }
    }
  }
  return pairs;
}

test("BUG: RStarTree bulkLoad packs leaves that straddle STR slabs", () => {
  // With distinct coordinates, Sort-Tile-Recursive slabs are disjoint on the first axis and the
  // leaves inside a slab are disjoint on the next, so no two packed leaves may overlap. Slab
  // sizes that were not whole multiples of the leaf size let leaves straddle two slabs.
  for (const [count, maxEntries, dimensions] of [
    [1000, 8, 2],
    [500, 6, 3],
    [37, 4, 2],
  ] as const) {
    const random = seeded(count + maxEntries);
    const items: Array<[Bounds, string]> = [];
    for (let index = 0; index < count; index++) {
      const point = Array.from({ length: dimensions }, () => random());
      items.push([box(point, point), `p${index}`]);
    }
    const tree = new RStarTree<string>({ dimensions, maxEntries });
    tree.bulkLoad(items);
    assert.equal(tree.validate(), true);
    assert.equal(overlappingLeafPairs(tree), 0, `${count}/${maxEntries}/${dimensions}`);
  }
});

test("BUG: RStarTree with minEntries 1 grows linearly on nested boxes", () => {
  // Each new box contains every earlier one. With minEntries 1 the split put a single child in
  // one group every time, so the tree became a chain of unary nodes (height 43 for 300 boxes).
  const tree = new RStarTree<number>({ dimensions: 2, maxEntries: 8, minEntries: 1 });
  for (let index = 0; index < 300; index++) {
    tree.insert(box([-index, -index], [index, index]), index);
  }
  assert.equal(tree.validate(), true);
  assert.ok(tree.height <= Math.ceil(Math.log2(300)), `height ${tree.height}`);
});

test("BUG: RStarTree forced reinsertion cascades on diagonal insertion and overflows the stack", () => {
  // Reinsertion was allowed once per node instead of once per level, so one insertion could
  // trigger thousands of nested reinsertions (Θ(n) work) and finally a RangeError.
  const tree = new RStarTree<number>({ dimensions: 2, maxEntries: 4 });
  const counter = tree as unknown as { _reinsertions: number };
  for (let index = 0; index < 10_000; index++) {
    const before = counter._reinsertions;
    tree.insert(box([index, index], [index + 1, index + 1]), index);
    const reinsertions = counter._reinsertions - before;
    assert.ok(
      reinsertions < tree.height,
      `insert ${index} reinserted ${reinsertions} times at height ${tree.height}`,
    );
  }
  assert.equal(tree.validate(), true);
  assert.equal(tree.size, 10_000);
});

test("BUG: RStarTree delete reinserts every record of a dissolved subtree", () => {
  // CondenseTree must reinsert the children of an eliminated internal node as subtrees at their
  // own level. Flattening the subtree to records made one deletion touch tens of thousands of
  // record boxes (Θ(subtree · log n) work) on a 4000-entry tree.
  const boxes = Array.from({ length: 4000 }, (_, index) => box([index, 0], [index + 1, 1]));
  const tree = new RStarTree<number>({ dimensions: 2, maxEntries: 8 });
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

test("BUG: RStarTree validate accepts records out of insertion order", () => {
  const tree = new RStarTree<number>({ dimensions: 2, maxEntries: 4 });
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
