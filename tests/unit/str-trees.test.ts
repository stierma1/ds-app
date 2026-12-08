import test from "node:test";
import assert from "node:assert/strict";

import { RTree, STRTree, UnsupportedError } from "../../src/index.ts";
import type { Bounds, Point } from "../../src/index.ts";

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

interface InspectNode {
  leaf: boolean;
  bounds: Bounds;
  entries: unknown[];
  children: InspectNode[];
}

function nodesByDepth(tree: STRTree<unknown>): InspectNode[][] {
  const levels: InspectNode[][] = [];
  const root = (tree as unknown as { root: InspectNode | null }).root;
  let level = root === null ? [] : [root];
  while (level.length > 0) {
    levels.push(level);
    level = level.flatMap((node) => (node.leaf ? [] : node.children));
  }
  return levels;
}

function randomEntries(
  count: number,
  dimensions: number,
  seed: number,
): Array<[Bounds, number]> {
  const random = seeded(seed);
  const entries: Array<[Bounds, number]> = [];
  for (let index = 0; index < count; index++) {
    const min = Array.from({ length: dimensions }, () => Math.floor(random() * 100));
    const max = min.map((value) => value + (random() < 0.3 ? 0 : Math.floor(random() * 8)));
    entries.push([box(min, max), index]);
  }
  return entries;
}

test("STRTree packs a static tree and rejects insert and delete", () => {
  const tree = new STRTree<string>({ dimensions: 2 });
  assert.equal(tree.maxEntries, 8);
  assert.equal(tree.height, 0);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.search(box([0, 0], [1, 1])), []);
  assert.throws(() => tree.insert(box([0, 0], [1, 1]), "a"), UnsupportedError);
  assert.throws(() => tree.delete(box([0, 0], [1, 1])), UnsupportedError);

  tree.build([
    [box([0, 0], [2, 2]), "a"],
    [box([5, 5], [7, 7]), "b"],
  ]);
  assert.deepEqual(tree.search(box([1, 1], [6, 6])), ["a", "b"]);
  assert.deepEqual(tree.nearest([8, 8], 1), [{ value: "b", distance: Math.SQRT2 }]);
  assert.deepEqual(tree.range([0, 0], 0).map((hit) => hit.value), ["a"]);
  assert.deepEqual(tree.toArray(), ["a", "b"]);
  assert.equal(tree.validate(), true);

  assert.throws(() => new STRTree({ dimensions: 0 }), RangeError);
  assert.throws(() => new STRTree({ dimensions: 2, maxEntries: 1 }), RangeError);
  assert.throws(() => new STRTree({ dimensions: 2, maxEntries: 2.5 }), TypeError);
  assert.throws(() => tree.build([[box([1, 0], [0, 1]), "reversed"]]), RangeError);
  assert.deepEqual(tree.toArray(), ["a", "b"], "a failed build leaves the contents unchanged");
  assert.throws(() => tree.nearest([0, 0], -1), RangeError);
  assert.throws(() => tree.search(box([0, 0, 0], [1, 1, 1])), RangeError);
});

test("STRTree produces nearly full nodes at one depth and matches a linear scan", () => {
  for (const [count, maxEntries, dimensions] of [
    [1, 4, 2],
    [9, 8, 2],
    [1000, 8, 2],
    [777, 5, 3],
    [64, 2, 1],
  ] as const) {
    const entries = randomEntries(count, dimensions, count * 7 + maxEntries);
    const tree = new STRTree<number>({ dimensions, maxEntries });
    tree.bulkLoad(entries);
    assert.equal(tree.validate(), true);
    assert.equal(tree.size, count);
    const levels = nodesByDepth(tree);
    assert.ok(tree.height <= Math.ceil(Math.log(count) / Math.log(Math.ceil(maxEntries / 2))) + 1);
    for (const level of levels.slice(1)) {
      for (const node of level) {
        const items = node.leaf ? node.entries.length : node.children.length;
        assert.ok(items >= Math.ceil(maxEntries / 2) && items <= maxEntries);
      }
    }
    const random = seeded(count);
    for (let query = 0; query < 25; query++) {
      const min = Array.from({ length: dimensions }, () => random() * 100);
      const window = box(min, min.map((value) => value + 15));
      const expected = entries
        .filter(([bounds]) =>
          bounds.min.every(
            (_, axis) =>
              (bounds.max[axis] as number) >= (window.min[axis] as number) &&
              (bounds.min[axis] as number) <= (window.max[axis] as number),
          ),
        )
        .map(([, value]) => value);
      assert.deepEqual(tree.search(window), expected);

      const reference = new RTree<number>({ dimensions });
      reference.bulkLoad(entries);
      assert.deepEqual(tree.nearest(min, 5), reference.nearest(min, 5));
      assert.deepEqual(tree.range(min, 12), reference.range(min, 12));
    }
  }
});

test("STRTree leaves of distinct points never overlap", () => {
  const random = seeded(99);
  const entries: Array<[Bounds, number]> = [];
  for (let index = 0; index < 2000; index++) {
    const point = [random(), random()];
    entries.push([box(point, point), index]);
  }
  const tree = new STRTree<number>({ dimensions: 2, maxEntries: 10 });
  tree.build(entries);
  const leaves = (nodesByDepth(tree).at(-1) ?? []) as InspectNode[];
  for (let i = 0; i < leaves.length; i++) {
    for (let j = i + 1; j < leaves.length; j++) {
      const a = (leaves[i] as InspectNode).bounds;
      const b = (leaves[j] as InspectNode).bounds;
      const overlap = a.min.every(
        (_, axis) =>
          (a.max[axis] as number) >= (b.min[axis] as number) &&
          (b.max[axis] as number) >= (a.min[axis] as number),
      );
      assert.equal(overlap, false);
    }
  }
});

test("STRTree serialization round-trips and rejects malformed payloads", () => {
  const entries = randomEntries(120, 3, 5);
  const tree = new STRTree<number>({ dimensions: 3, maxEntries: 6 });
  tree.build(entries);
  const copy = STRTree.deserialize<number>(tree.serialize());
  assert.deepEqual(copy.toArray(), tree.toArray());
  assert.equal(copy.maxEntries, 6);
  assert.equal(copy.validate(), true);
  assert.deepEqual(copy.search(box([0, 0, 0], [50, 50, 50])), tree.search(box([0, 0, 0], [50, 50, 50])));
  assert.equal(STRTree.deserialize<number>(tree.serialize(), { maxEntries: 3 }).maxEntries, 3);

  const payload = JSON.parse(tree.serialize()) as Record<string, unknown>;
  assert.throws(() => STRTree.deserialize({ ...payload, type: "RTree" }), TypeError);
  assert.throws(() => STRTree.deserialize({ ...payload, maxEntries: 1 }), TypeError);
  assert.throws(
    () => STRTree.deserialize({ ...payload, entries: [[{ min: [1, 0, 0], max: [0, 1, 1] }, 1]] }),
    TypeError,
  );
  assert.throws(() => STRTree.deserialize(tree.serialize(), { dimensions: 2 }), TypeError);
});

test("STRTree validate detects a corrupted node box and a size mismatch", () => {
  const tree = new STRTree<number>({ dimensions: 2, maxEntries: 4 });
  tree.build(randomEntries(50, 2, 3));
  const root = (tree as unknown as { root: InspectNode }).root;
  ((root.children[0] as InspectNode).bounds.min as number[])[0] = -1000;
  assert.equal(typeof tree.validate(), "string");

  const other = new STRTree<number>({ dimensions: 2, maxEntries: 4 });
  other.build(randomEntries(10, 2, 4));
  (other as unknown as { _size: number })._size = 9;
  assert.equal(typeof other.validate(), "string");
});

test("BUG: STRTree validate ignores record order and record boxes", () => {
  const items: Array<[Bounds, number]> = [];
  for (let index = 0; index < 40; index++) {
    items.push([box([index % 7, Math.floor(index / 7)], [index % 7 + 0.5, Math.floor(index / 7) + 0.5]), index]);
  }
  const fresh = (): STRTree<number> => {
    const tree = new STRTree<number>({ dimensions: 2, maxEntries: 4 });
    tree.build(items);
    assert.equal(tree.validate(), true);
    return tree;
  };
  type Record = { seq: number; bounds: { min: number[]; max: number[] } };
  const recordsOf = (tree: STRTree<number>): Record[] =>
    (tree as unknown as { records: Record[] }).records;

  const swapped = fresh();
  const records = recordsOf(swapped);
  [records[3], records[4]] = [records[4] as Record, records[3] as Record];
  assert.notEqual(swapped.validate(), true);

  const broken = fresh();
  (recordsOf(broken)[5] as Record).bounds.min[0] = Number.NaN;
  assert.notEqual(broken.validate(), true);
});
