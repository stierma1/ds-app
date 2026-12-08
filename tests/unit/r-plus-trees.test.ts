import test from "node:test";
import assert from "node:assert/strict";

import { RPlusTree } from "../../src/index.ts";
import type {
  Bounds,
  Point,
  RPlusTreeOptions,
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

function physicalCopies(tree: RPlusTree<string>): Map<string, number> {
  const copies = new Map<string, number>();
  const stack: Array<{
    leaf: boolean;
    entries: Array<{ value: string }>;
    children: unknown[];
  }> = [
    (
      tree as unknown as {
        root: {
          leaf: boolean;
          entries: Array<{ value: string }>;
          children: unknown[];
        };
      }
    ).root,
  ];
  while (stack.length > 0) {
    const node = stack.pop();
    if (node === undefined) {
      continue;
    }
    if (node.leaf) {
      for (const entry of node.entries) {
        copies.set(entry.value, (copies.get(entry.value) ?? 0) + 1);
      }
    } else {
      stack.push(
        ...(node.children as Array<{
          leaf: boolean;
          entries: Array<{ value: string }>;
          children: unknown[];
        }>),
      );
    }
  }
  return copies;
}

function assertQueryParity(
  tree: RPlusTree<string>,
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
        expected.slice(0, k).map(({ value, distance }) => ({ value, distance })),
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

test("RPlusTree implements the shared spatial-index contract", () => {
  const tree = new RPlusTree<string>({ dimensions: 2 });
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

test("RPlusTree validates options, bounds, values, and query arguments", () => {
  assert.throws(() => new RPlusTree({} as RPlusTreeOptions), TypeError);
  assert.throws(() => new RPlusTree({ dimensions: 0 }), RangeError);
  assert.throws(() => new RPlusTree({ dimensions: 1.5 }), TypeError);
  assert.throws(
    () => new RPlusTree({ dimensions: 2, maxEntries: 1 }),
    RangeError,
  );
  assert.throws(
    () => new RPlusTree({ dimensions: 2, maxEntries: 2.5 }),
    TypeError,
  );
  assert.throws(
    () => new RPlusTree({ dimensions: 2, maxEntries: 8, minEntries: 0 }),
    RangeError,
  );
  assert.throws(
    () => new RPlusTree({ dimensions: 2, maxEntries: 8, minEntries: 5 }),
    RangeError,
  );
  assert.throws(
    () => new RPlusTree({ dimensions: 2, minEntries: 1.5 }),
    TypeError,
  );

  const tree = new RPlusTree<string>({ dimensions: 2 });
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
  assert.throws(() => tree.range([0, 0], Number.POSITIVE_INFINITY), TypeError);

  tree.insert(box([1, 1], [1, 1]), "point");
  assert.deepEqual(tree.search(box([1, 1], [1, 1])), ["point"]);
  assert.equal(tree.validate(), true);
});

test("RPlusTree duplicates entries across overlapping leaves without duplicating results", () => {
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 3 });
  const entries: Array<[Bounds, string]> = [
    [box([0, 0], [1, 1]), "a"],
    [box([10, 10], [11, 11]), "b"],
    [box([20, 20], [21, 21]), "c"],
    [box([30, 30], [31, 31]), "d"],
    [box([5, 5], [25, 25]), "span"],
    [box([0, 0], [31, 31]), "all"],
  ];
  for (const [bounds, value] of entries) {
    tree.insert(bounds, value);
  }
  assert.equal(tree.size, entries.length);
  assert.equal(tree.validate(), true);

  const copies = physicalCopies(tree);
  assert.ok(
    [...copies.values()].some((count) => count > 1),
    "at least one entry is stored in several leaves",
  );
  const allValues = [...tree];
  assert.equal(new Set(allValues).size, entries.length);
  assert.deepEqual(tree.search(box([0, 0], [31, 31])), allValues);

  assert.equal(tree.delete(box([20, 20], [21, 21]), "c"), true);
  assert.equal(tree.validate(), true);
  assert.equal(tree.size, entries.length - 1);
  assert.deepEqual(tree.toArray(), [
    "a",
    "b",
    "d",
    "span",
    "all",
  ]);
  for (const count of physicalCopies(tree).values()) {
    assert.ok(count >= 1);
  }
});

test("RPlusTree matches a linear model over randomized operations", () => {
  for (const dimensions of [2, 3]) {
    for (const maxEntries of [2, 3, 8]) {
      const random = seeded(
        0x21_0000 + dimensions * 97 + maxEntries * 13,
      );
      const tree = new RPlusTree<string>({
        dimensions,
        maxEntries,
      });
      const model: ModelEntry[] = [];
      const label = `${dimensions}D/B=${maxEntries}`;

      for (let step = 0; step < 260; step++) {
        const choice = random();
        if (choice < 0.68 || model.length === 0) {
          const min = Array.from({ length: dimensions }, () =>
            Math.floor(random() * 14),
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
            const target = live[Math.floor(random() * live.length)] as ModelEntry;
            const useValue = random() < 0.5;
            const victim = model.find(
              (entry) =>
                entry.active &&
                sameBounds(entry.bounds, target.bounds) &&
                (!useValue || entry.value === target.value),
            );
            assert.equal(
              tree.delete(target.bounds, useValue ? target.value : undefined),
              victim !== undefined,
              `${label} step ${step}: delete`,
            );
            if (victim !== undefined) {
              victim.active = false;
            }
          }
        }

        assert.equal(
          tree.validate(),
          true,
          `${label} step ${step}: validate`,
        );

        if (step % 20 === 0) {
          const queries: Bounds[] = [];
          const points: Point[] = [];
          for (let query = 0; query < 3; query++) {
            const min = Array.from({ length: dimensions }, () =>
              Math.floor(random() * 14),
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
              Array.from({ length: dimensions }, () => random() * 16 - 1),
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
            new Array<number>(dimensions).fill(14),
          ),
        ],
        [
          new Array<number>(dimensions).fill(0),
          new Array<number>(dimensions).fill(7),
        ],
        `${label} final`,
      );
    }
  }
});

test("RPlusTree bulkLoad matches incremental insertion and stays dynamic", () => {
  const random = seeded(0x21_1000);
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

  const tree = new RPlusTree<string>({
    dimensions: 3,
    maxEntries: 6,
  });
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

  const alias = new RPlusTree<string>({ dimensions: 3, maxEntries: 6 });
  alias.build(entries);
  assert.deepEqual(alias.toArray(), entries.map(([, value]) => value));
  assert.equal(alias.validate(), true);

  const atomic = new RPlusTree<string>({ dimensions: 2 });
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

test("RPlusTree serialization round-trips logical entries and validates payloads", () => {
  const tree = new RPlusTree<string>({
    dimensions: 2,
    maxEntries: 5,
    minEntries: 2,
  });
  tree.insert(box([0, 0], [2, 2]), "a");
  tree.insert(box([5, 5], [7, 7]), "b");
  tree.insert(box([1, 1], [3, 3]), "c");

  const json = tree.serialize();
  const record = JSON.parse(json) as Record<string, unknown>;
  assert.equal(record.type, "RPlusTree");
  assert.equal(record.version, 1);
  assert.equal(record.dimensions, 2);
  assert.equal(record.maxEntries, 5);
  assert.equal(record.minEntries, 2);
  assert.deepEqual(record.entries, [
    [{ min: [0, 0], max: [2, 2] }, "a"],
    [{ min: [5, 5], max: [7, 7] }, "b"],
    [{ min: [1, 1], max: [3, 3] }, "c"],
  ]);

  const restored = RPlusTree.deserialize<string>(json);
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

  const overridden = RPlusTree.deserialize<string>(json, {
    maxEntries: 3,
  });
  assert.equal(overridden.maxEntries, 3);
  assert.equal(overridden.minEntries, 2);
  assert.deepEqual(overridden.toArray(), tree.toArray());

  assert.throws(
    () => RPlusTree.deserialize<string>(json, { dimensions: 3 }),
    TypeError,
  );
  assert.throws(() => RPlusTree.deserialize<string>("{"), TypeError);
  assert.throws(
    () =>
      RPlusTree.deserialize<string>({
        type: "RPlusTree",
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
      RPlusTree.deserialize<string>({
        type: "RPlusTree",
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
      RPlusTree.deserialize<string>({
        type: "RPlusTree",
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
      RPlusTree.deserialize<string>({
        type: "RPlusTree",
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
      RPlusTree.deserialize<string>({
        type: "RPlusTree",
        version: 1,
        dimensions: 2,
        maxEntries: 8,
        minEntries: 4,
        entries: [[{ min: [0, 0], max: [1, 1] }]],
      }),
    TypeError,
  );
});

test("RPlusTree validate reports deliberate structural corruption", () => {
  const tree = new RPlusTree<string>({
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
        children: Array<{
          bounds: { min: number[]; max: number[] };
          children: Array<{ bounds: { min: number[]; max: number[] } }>;
        }>;
      };
    }
  ).root;
  assert.ok(root.children.length > 0);
  const child = root.children[0];
  assert.ok(child);
  child.bounds.min[0] = -100;
  assert.equal(typeof tree.validate(), "string");

  const detached = new RPlusTree<string>({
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

test("BUG: RPlusTree with minEntries 1 grows linearly on nested boxes", () => {
  // Each new box contains every earlier one. With minEntries 1 the split put a single child in
  // one group every time, so the tree became a chain of unary nodes (height 43 for 300 boxes).
  const tree = new RPlusTree<number>({ dimensions: 2, maxEntries: 8, minEntries: 1 });
  for (let index = 0; index < 300; index++) {
    tree.insert(box([-index, -index], [index, index]), index);
  }
  assert.equal(tree.validate(), true);
  assert.ok(tree.height <= Math.ceil(Math.log2(300)), `height ${tree.height}`);
});

test("BUG: RPlusTree orphan reinsertion keeps stale copies and grows the copy count", () => {
  // Condensation reinserted orphans that still had copies elsewhere, so each churn added copies
  // next to the surviving ones; one entry reached 26 copies with maxEntries 4.
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 4 });
  const shared = box([0, 0], [1, 1]);
  const live: string[] = [];
  let next = 0;
  for (; next < 200; next++) {
    tree.insert(shared, `e${next}`);
    live.push(`e${next}`);
  }
  for (let round = 0; round < 1500; round++) {
    assert.equal(tree.delete(shared, live.shift()), true);
    tree.insert(shared, `e${next}`);
    live.push(`e${next++}`);
  }
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.toArray(), live);
  let largest = 0;
  for (const count of physicalCopies(tree).values()) {
    largest = Math.max(largest, count);
  }
  assert.ok(largest <= tree.maxEntries, `an entry has ${largest} copies`);
});

interface RegionNode {
  leaf: boolean;
  region: Bounds;
  bounds: Bounds | null;
  entries: Array<{ value: string }>;
  children: RegionNode[];
}

function rootOf(tree: RPlusTree<string>): RegionNode | null {
  return (tree as unknown as { root: RegionNode | null }).root;
}

function allNodes(tree: RPlusTree<string>): RegionNode[] {
  const out: RegionNode[] = [];
  const root = rootOf(tree);
  const stack = root === null ? [] : [root];
  while (stack.length > 0) {
    const node = stack.pop() as RegionNode;
    out.push(node);
    stack.push(...node.children);
  }
  return out;
}

function interiorsOverlap(a: Bounds, b: Bounds): boolean {
  return a.min.every(
    (_, axis) =>
      (a.max[axis] as number) > (b.min[axis] as number) &&
      (b.max[axis] as number) > (a.min[axis] as number),
  );
}

function randomBoxes(count: number, seed: number, side = 100, width = 5): Array<[Bounds, string]> {
  const random = seeded(seed);
  const out: Array<[Bounds, string]> = [];
  for (let index = 0; index < count; index++) {
    const x = random() * side;
    const y = random() * side;
    const w = random() * width;
    out.push([box([x, y], [x + w, y + random() * width]), `r${index}`]);
  }
  return out;
}

test("RPlusTree sibling regions and MBRs never overlap after inserts and deletes", () => {
  for (const maxEntries of [2, 4, 8]) {
    const tree = new RPlusTree<string>({ dimensions: 2, maxEntries });
    const entries = randomBoxes(600, maxEntries);
    for (const [bounds, value] of entries) {
      tree.insert(bounds, value);
    }
    for (const [bounds, value] of entries.slice(0, 250)) {
      assert.equal(tree.delete(bounds, value), true);
    }
    assert.equal(tree.validate(), true);
    for (const node of allNodes(tree)) {
      for (let i = 0; i < node.children.length; i++) {
        for (let j = i + 1; j < node.children.length; j++) {
          const a = node.children[i] as RegionNode;
          const b = node.children[j] as RegionNode;
          assert.equal(interiorsOverlap(a.region, b.region), false, "sibling regions overlap");
          if (a.bounds !== null && b.bounds !== null) {
            assert.equal(interiorsOverlap(a.bounds, b.bounds), false, "sibling MBRs overlap");
          }
        }
      }
    }
  }
});

test("RPlusTree point queries on distinct points follow a single root-to-leaf path", () => {
  const random = seeded(11);
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 6 });
  for (let index = 0; index < 3000; index++) {
    const point = [random(), random()];
    tree.insert(box(point, point), `p${index}`);
  }
  assert.equal(tree.validate(), true);
  const root = rootOf(tree) as RegionNode;
  for (let query = 0; query < 500; query++) {
    const point = [random(), random()];
    let level = [root];
    while (level.length > 0) {
      assert.ok(level.length <= 1, "a point query entered two siblings");
      level = level.flatMap((node) =>
        node.children.filter(
          (child) =>
            child.bounds !== null &&
            child.bounds.min.every(
              (_, axis) =>
                (child.bounds as Bounds).min[axis] as number <= (point[axis] as number) &&
                (point[axis] as number) <= ((child.bounds as Bounds).max[axis] as number),
            ),
        ),
      );
    }
  }
});

test("RPlusTree copies a spanning box into every leaf region it crosses", () => {
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 4 });
  for (let x = 0; x < 20; x++) {
    for (let y = 0; y < 20; y++) {
      tree.insert(box([x * 5, y * 5], [x * 5 + 1, y * 5 + 1]), `c${x},${y}`);
    }
  }
  const spanning = box([0, 48], [100, 49]);
  tree.insert(spanning, "bar");
  assert.equal(tree.validate(), true);
  const leaves = allNodes(tree).filter((node) => node.leaf);
  const crossed = leaves.filter((leaf) =>
    leaf.region.min.every(
      (_, axis) =>
        (leaf.region.max[axis] as number) >= (spanning.min[axis] as number) &&
        (leaf.region.min[axis] as number) <= (spanning.max[axis] as number),
    ),
  );
  assert.ok(crossed.length > 1);
  for (const leaf of crossed) {
    assert.ok(leaf.entries.some((entry) => entry.value === "bar"));
  }
  assert.equal(physicalCopies(tree).get("bar"), crossed.length);
  assert.deepEqual(tree.search(box([2, 48.5], [2, 48.5])), ["bar"]);
  assert.deepEqual(tree.search(box([97, 48.5], [97, 48.5])), ["bar"]);
  assert.equal(tree.delete(spanning, "bar"), true);
  assert.equal(physicalCopies(tree).has("bar"), false);
  assert.equal(tree.validate(), true);
});

test("RPlusTree keeps boxes that cannot be cut cheaply in one oversized leaf", () => {
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 4 });
  for (let index = 0; index < 40; index++) {
    tree.insert(box([-index, -index], [index + 1, index + 1]), `n${index}`);
  }
  assert.equal(tree.validate(), true);
  assert.equal(tree.height, 1);
  assert.deepEqual(tree.search(box([0, 0], [0, 0])).length, 40);
  for (const [bounds, value] of randomBoxes(200, 3, 400)) {
    tree.insert(bounds, value);
  }
  assert.equal(tree.validate(), true);
  assert.equal(tree.search(box([0.5, 0.5], [0.5, 0.5])).length >= 40, true);
});

test("RPlusTree reorganizes after many deletions and keeps space linear", () => {
  const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 4 });
  const entries = randomBoxes(4000, 21, 400, 3);
  for (const [bounds, value] of entries) {
    tree.insert(bounds, value);
  }
  for (const [bounds, value] of entries.slice(0, 3900)) {
    assert.equal(tree.delete(bounds, value), true);
  }
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.toArray(), entries.slice(3900).map(([, value]) => value));
  const leaves = allNodes(tree).filter((node) => node.leaf).length;
  assert.ok(leaves <= 100, `${leaves} leaves for 100 entries`);
  let copies = 0;
  for (const count of physicalCopies(tree).values()) {
    copies += count;
  }
  assert.ok(copies <= 3 * tree.size, `${copies} copies for ${tree.size} entries`);
});

test("RPlusTree space stays linear at constant density", () => {
  for (const count of [1000, 8000]) {
    const side = Math.sqrt((count * 8.33) / 2);
    const tree = new RPlusTree<string>({ dimensions: 2, maxEntries: 8 });
    for (const [bounds, value] of randomBoxes(count, count, side)) {
      tree.insert(bounds, value);
    }
    let copies = 0;
    for (const count of physicalCopies(tree).values()) {
      copies += count;
    }
    assert.ok(copies / count < 4, `${(copies / count).toFixed(2)} copies per entry at n=${count}`);
  }
});

test("BUG: RPlusTree validate accepts records out of insertion order", () => {
  const tree = new RPlusTree<number>({ dimensions: 2, maxEntries: 4 });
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

test("BUG: RPlusTree finds no leaf cut between coordinates whose difference overflows", () => {
  // The cut sat at `low + (high - low) / 2`; for -1e308 and 1e308 the difference overflows to
  // Infinity, so the only separating plane was skipped and a leaf whose boxes share no common
  // point stayed oversized. validate() used the same arithmetic and did not notice.
  for (const [low, high] of [[-1e308, 1e308], [-Number.MAX_VALUE, Number.MAX_VALUE]] as const) {
    const tree = new RPlusTree<string>({ dimensions: 1, maxEntries: 2 });
    tree.insert(box([low], [low]), "a");
    tree.insert(box([low], [low]), "b");
    tree.insert(box([high], [high]), "c");
    assert.equal(tree.validate(), true);
    assert.equal(tree.height, 2, `${low}..${high}`);
    assert.deepEqual(tree.search(box([0], [high])), ["c"]);
  }
});
