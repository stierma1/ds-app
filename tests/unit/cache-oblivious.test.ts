import test from "node:test";
import assert from "node:assert/strict";

import {
  CacheObliviousBTree,
  ConcurrentModificationError,
  FunnelHeap,
  PackedMemoryArray,
  SimulatedBlockModel,
  UnsupportedError,
  VebLayoutTree,
  funnelSort,
} from "../../src/index.ts";
import { runOrderedMapConformance } from "./ordered-map-conformance.ts";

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

function expectedPredecessor(
  keys: readonly number[],
  key: number,
): number | undefined {
  let result: number | undefined;
  for (const candidate of keys) {
    if (candidate < key) {
      result = candidate;
    } else {
      break;
    }
  }
  return result;
}

function expectedSuccessor(
  keys: readonly number[],
  key: number,
): number | undefined {
  for (const candidate of keys) {
    if (candidate > key) {
      return candidate;
    }
  }
  return undefined;
}

test("SimulatedBlockModel counts misses and evicts least-recently used blocks", () => {
  const model = new SimulatedBlockModel({ blockSize: 2, cacheSize: 4 });
  assert.equal(model.blockSize, 2);
  assert.equal(model.cacheSize, 4);
  assert.equal(model.cacheBlocks, 2);
  assert.equal(model.access(0), true);
  assert.equal(model.access(1), false);
  assert.equal(model.access(2), true);
  assert.equal(model.access(0), false);
  assert.equal(model.access(4), true);
  // Block 0 was refreshed, so block 2 is the least recently used victim.
  assert.equal(model.access(2), true);
  assert.equal(model.transfers, 4);
  model.reset();
  assert.equal(model.transfers, 0);
  assert.equal(model.access(0), true);
  assert.throws(() => model.access(-1), RangeError);
  assert.throws(() => model.access(1.5), TypeError);
  assert.throws(() => new SimulatedBlockModel({ blockSize: 0 }), RangeError);
  assert.throws(
    () => new SimulatedBlockModel({ blockSize: 8, cacheSize: 4 }),
    RangeError,
  );
});

test("VebLayoutTree differential-tests against a sorted model", () => {
  const random = seeded(0x30_0001);
  for (let trial = 0; trial < 40; trial++) {
    const count = randomInt(random, 0, 160);
    const model = new Map<number, string>();
    while (model.size < count) {
      const key = randomInt(random, 0, 400);
      model.set(key, `v${key}`);
    }
    const entries: Array<[number, string]> = [];
    for (const entry of model) {
      entries.push(entry);
    }
    const tree = VebLayoutTree.fromEntries(entries);
    assert.equal(tree.size, model.size);
    assert.equal(tree.validate(), true);
    const keys = [...model.keys()].sort((a, b) => a - b);
    assert.deepEqual(
      tree.toArray(),
      keys.map((key): [number, string] => [key, model.get(key) as string]),
    );
    assert.deepEqual(
      [...tree.range()].map(([key]) => key),
      keys,
    );
    for (let query = 0; query < 60; query++) {
      const key = randomInt(random, -10, 410);
      assert.equal(tree.get(key), model.get(key), `get(${key})`);
      const predecessor = expectedPredecessor(keys, key);
      const successor = expectedSuccessor(keys, key);
      assert.deepEqual(
        tree.predecessor(key),
        predecessor === undefined
          ? undefined
          : [predecessor, model.get(predecessor) as string],
        `predecessor(${key})`,
      );
      assert.deepEqual(
        tree.successor(key),
        successor === undefined
          ? undefined
          : [successor, model.get(successor) as string],
        `successor(${key})`,
      );
    }
    const lo = randomInt(random, 0, 400);
    const hi = lo + randomInt(random, 0, 100);
    assert.deepEqual(
      [...tree.range(lo, hi)].map(([key]) => key),
      keys.filter((key) => key >= lo && key <= hi),
      `range(${lo}, ${hi})`,
    );
  }
});

test("VebLayoutTree deduplicates entries and supports fromKeys", () => {
  const tree = VebLayoutTree.fromEntries(
    [[9, "nine"], [2, "two"], [9, "updated"], [0, "zero"]],
  );
  assert.deepEqual(tree.toArray(), [[0, "zero"], [2, "two"], [9, "updated"]]);
  assert.equal(tree.get(9), "updated");
  const byKeys = VebLayoutTree.fromKeys([3, 1, 3, 2]);
  assert.deepEqual(byKeys.toArray(), [[1, 1], [2, 2], [3, 3]]);
  assert.throws(
    () => VebLayoutTree.fromSortedEntries([[4, "a"], [1, "b"]]),
    RangeError,
  );
});

test("VebLayoutTree rejects mutation and validates junk input", () => {
  const tree = VebLayoutTree.fromEntries([[1, "a"], [2, "b"], [3, "c"]]);
  assert.throws(() => tree.set(4, "d"), UnsupportedError);
  assert.throws(() => tree.delete(1), UnsupportedError);
  assert.throws(() => tree.clear(), UnsupportedError);
  assert.equal(tree.validate(), true);
  const raw = tree as unknown as { _keys: Array<number | undefined> };
  const first = raw._keys[0];
  raw._keys[0] = raw._keys[1];
  raw._keys[1] = first;
  assert.notEqual(tree.validate(), true);
});

test("VebLayoutTree serializes, deserializes, and starts empty", () => {
  const empty = VebLayoutTree.fromEntries<number, string>([]);
  assert.equal(empty.size, 0);
  assert.equal(empty.get(1), undefined);
  assert.equal(empty.predecessor(1), undefined);
  assert.equal(empty.successor(1), undefined);
  assert.deepEqual([...empty.range()], []);
  assert.equal(empty.validate(), true);

  const tree = VebLayoutTree.fromEntries([[5, "five"], [1, "one"], [300, "max"]]);
  const json = tree.serialize();
  const record = JSON.parse(json) as { type: unknown; version: unknown };
  assert.equal(record.type, "VebLayoutTree");
  assert.equal(record.version, 1);
  const restored = VebLayoutTree.deserialize<number, string>(json);
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(
    () => VebLayoutTree.deserialize({ type: "VebLayoutTree", version: 1, entries: [[2, "a"], [1, "b"]] }),
    RangeError,
  );
});

test("VebLayoutTree transfers scale with the block size", () => {
  const pairs: Array<[number, number]> = [];
  for (let key = 0; key < 4096; key++) {
    pairs.push([key, key]);
  }
  const probes: number[] = [];
  const random = seeded(0x30_0002);
  for (let index = 0; index < 200; index++) {
    probes.push(randomInt(random, 0, 4095));
  }
  let previous = Number.POSITIVE_INFINITY;
  for (const blockSize of [8, 64, 512]) {
    const model = new SimulatedBlockModel({ blockSize, cacheSize: blockSize * 4 });
    const tree = VebLayoutTree.fromSortedEntries(pairs, { blockModel: model });
    model.reset();
    for (const probe of probes) {
      tree.get(probe);
    }
    const transfers = tree.transfers;
    assert.ok(transfers > 0);
    assert.ok(
      transfers < previous,
      `expected fewer transfers at B=${blockSize}, got ${transfers} versus ${previous}`,
    );
    previous = transfers;
  }
});

test("PackedMemoryArray differential-tests insertions and deletions", () => {
  const array = new PackedMemoryArray<number>((a, b) => a - b);
  const model: number[] = [];
  const random = seeded(0x30_0003);
  for (let step = 0; step < 4000; step++) {
    const value = randomInt(random, 0, 300);
    if (random() < 0.62) {
      array.insert(value);
      const rank = model.findIndex((candidate) => candidate >= value);
      const at = rank < 0 ? model.length : rank;
      model.splice(at, 0, value);
      assert.equal(array.size, model.length);
      assert.equal(array.at(at), value);
    } else {
      const removed = array.delete(value);
      const rank = model.indexOf(value);
      assert.equal(removed, rank >= 0, `delete(${value})`);
      if (rank >= 0) {
        model.splice(rank, 1);
      }
    }
    assert.equal(array.size, model.length, `size at step ${step}`);
    if (step % 41 === 0) {
      assert.equal(array.validate(), true, `validate at step ${step}: ${array.validate()}`);
      assert.deepEqual(array.toArray(), model);
      assert.equal(array.capacity & (array.capacity - 1), 0);
    }
  }
  assert.deepEqual(array.toArray(), model);
  assert.equal(array.validate(), true);
});

test("PackedMemoryArray scans ranges, indexes, and iterates fail-fast", () => {
  const array = PackedMemoryArray.from([9, 2, 7, 4, 2], (a, b) => a - b);
  assert.deepEqual([...array], [2, 2, 4, 7, 9]);
  assert.deepEqual([...array.scan(2, 7)], [2, 2, 4, 7]);
  assert.deepEqual([...array.scan(3)], [4, 7, 9]);
  assert.deepEqual([...array.scan(undefined, 3)], [2, 2]);
  assert.equal(array.at(0), 2);
  assert.equal(array.at(5), undefined);
  assert.equal(array.indexOf(7), 3);
  assert.equal(array.indexOf(5), -1);
  assert.equal(array.lowerBound(5), 3);
  assert.equal(array.delete(5), false);
  assert.equal(array.deleteAt(1), true);
  assert.deepEqual([...array], [2, 4, 7, 9]);
  assert.equal(array.setAt(0, 3), true);
  assert.deepEqual([...array], [3, 4, 7, 9]);
  assert.throws(() => array.at(0.5), TypeError);
  assert.throws(() => array.insert(undefined as never), TypeError);
  const iterator = array[Symbol.iterator]();
  iterator.next();
  array.insert(5);
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(array.validate(), true);
});

test("PackedMemoryArray validates, detects corruption, and serializes", () => {
  const array = PackedMemoryArray.from([1, 4, 7, 10, 13], (a, b) => a - b);
  const json = array.serialize();
  const record = JSON.parse(json) as { type: unknown; version: unknown; values: unknown };
  assert.equal(record.type, "PackedMemoryArray");
  assert.equal(record.version, 1);
  assert.deepEqual(record.values, [1, 4, 7, 10, 13]);
  const restored = PackedMemoryArray.deserialize<number>(json, (a, b) => a - b);
  assert.deepEqual(restored.toArray(), array.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(
    () => PackedMemoryArray.deserialize({ type: "PackedMemoryArray", version: 1, values: [1, undefined] }),
    TypeError,
  );

  const raw = array as unknown as {
    _data: Array<number | undefined>;
    _positions: number[];
    _capacity: number;
    _size: number;
  };
  const original = raw._data[raw._positions[0] as number];
  raw._data[raw._positions[0] as number] = 999;
  assert.match(String(array.validate()), /ordered/);
  raw._data[raw._positions[0] as number] = original;
  assert.equal(array.validate(), true);

  raw._capacity = 1024;
  raw._data.length = 1024;
  assert.match(String(array.validate()), /density/);
});

test("PackedMemoryArray clears and rebuilds", () => {
  const array = new PackedMemoryArray<number>((a, b) => a - b, { capacity: 5 });
  assert.equal(array.capacity, 8);
  array.build([5, 1, 3]);
  assert.deepEqual(array.toArray(), [1, 3, 5]);
  array.clear();
  assert.equal(array.size, 0);
  assert.equal(array.capacity, 4);
  assert.deepEqual(array.toArray(), []);
  assert.equal(array.validate(), true);
});

runOrderedMapConformance({
  name: "CacheObliviousBTree",
  type: "CacheObliviousBTree",
  create: () =>
    new CacheObliviousBTree<number, string>((a, b) => a - b),
  deserialize: (json) =>
    CacheObliviousBTree.deserialize<number, string>(json, (a, b) => a - b),
});

test("CacheObliviousBTree supports order statistics and simulated transfers", () => {
  const model = new SimulatedBlockModel({ blockSize: 32, cacheSize: 256 });
  const tree = new CacheObliviousBTree<number, number>((a, b) => a - b, {
    blockModel: model,
  });
  for (let key = 0; key < 2048; key++) {
    tree.set(key, key * 10);
  }
  model.reset();
  for (let probe = 0; probe < 500; probe += 7) {
    assert.equal(tree.get(probe), probe * 10);
  }
  assert.ok(tree.transfers > 0);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.predecessor(100), [99, 990]);
  assert.deepEqual(tree.successor(100), [101, 1010]);
  assert.deepEqual(tree.at(3), [3, 30]);
  assert.equal(tree.indexOf(7), 7);
  assert.equal(tree.indexOf(-1), -1);
  assert.equal(tree.at(-1), undefined);
  assert.throws(() => tree.at(0.5), TypeError);
  assert.equal(tree.capacity & (tree.capacity - 1), 0);
});

test("CacheObliviousBTree rejects malformed serialized input", () => {
  const tree = new CacheObliviousBTree<number, string>((a, b) => a - b);
  tree.set(1, "a");
  tree.set(3, "c");
  const json = tree.serialize();
  const restored = CacheObliviousBTree.deserialize<number, string>(
    json,
    (a, b) => a - b,
  );
  assert.deepEqual(restored.toArray(), [[1, "a"], [3, "c"]]);
  assert.throws(
    () =>
      CacheObliviousBTree.deserialize(
        {
          type: "CacheObliviousBTree",
          version: 1,
          entries: [[3, "c"], [1, "a"]],
        },
        (a: number, b: number) => a - b,
      ),
    TypeError,
  );
});

test("CacheObliviousBTree validate detects a corrupted packed array", () => {
  const tree = new CacheObliviousBTree<number, string>((a, b) => a - b);
  for (const key of [1, 2, 3, 4, 5]) {
    tree.set(key, `v${key}`);
  }
  const raw = tree as unknown as {
    _array: { _data: Array<{ key: number } | undefined>; _positions: number[] };
  };
  const slot = raw._array._positions[0] as number;
  raw._array._data[slot] = { key: 99 };
  assert.notEqual(tree.validate(), true);
});

test("FunnelHeap pops in order, supports duplicates, and validates", () => {
  const heap = new FunnelHeap<number>((a, b) => a - b);
  assert.equal(heap.peek(), undefined);
  assert.equal(heap.pop(), undefined);
  for (const value of [9, 3, 3, 7, 1]) {
    heap.push(value);
  }
  assert.equal(heap.size, 5);
  assert.equal(heap.peek(), 1);
  assert.equal(heap.validate(), true);
  assert.deepEqual(
    [heap.pop(), heap.pop(), heap.pop(), heap.pop(), heap.pop()],
    [1, 3, 3, 7, 9],
  );
  assert.equal(heap.pop(), undefined);
  assert.equal(heap.validate(), true);
  assert.equal(heap.size, 0);
});

test("FunnelHeap serializes, rebuilds, and invalidates iterators", () => {
  const heap = new FunnelHeap<number>((a, b) => a - b);
  heap.build([5, 1, 5, 3, 2]);
  const json = heap.serialize();
  const record = JSON.parse(json) as { type: unknown; values: unknown };
  assert.equal(record.type, "FunnelHeap");
  const restored = FunnelHeap.deserialize<number>(json, (a, b) => a - b);
  assert.deepEqual(restored.toArray().sort((a, b) => a - b), [1, 2, 3, 5, 5]);
  assert.equal(restored.validate(), true);
  assert.throws(
    () => FunnelHeap.deserialize({ type: "FunnelHeap", version: 1, values: [1, undefined] }),
    TypeError,
  );

  const iterator = heap[Symbol.iterator]();
  iterator.next();
  heap.push(4);
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  const raw = heap as unknown as { _funnel: number[] };
  raw._funnel[0] = 99;
  assert.notEqual(heap.validate(), true);
});

test("funnelSort matches Array.prototype.sort on many shapes", () => {
  const random = seeded(0x30_0004);
  const cases: number[][] = [
    [],
    [1],
    [2, 1],
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
    Array.from({ length: 1000 }, () => randomInt(random, -500, 500)),
    Array.from({ length: 257 }, () => randomInt(random, 0, 5)),
  ];
  for (const input of cases) {
    const expected = [...input].sort((a, b) => a - b);
    assert.deepEqual(funnelSort(input, (a, b) => a - b), expected);
    assert.deepEqual(input, [...input]);
  }
  const words = ["pear", "apple", "fig", "banana", "apple", "date"];
  assert.deepEqual(
    funnelSort(words, (a, b) => (a < b ? -1 : a > b ? 1 : 0)),
    [...words].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
  );
});
