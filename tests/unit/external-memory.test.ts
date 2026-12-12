import test from "node:test";
import assert from "node:assert/strict";

import {
  BufferTree,
  ExternalIntervalTree,
  ExternalPriorityQueue,
  ExternalPrioritySearchTree,
  externalSort,
  MemoryBlockStore,
} from "../../src/external-memory/index.ts";
import { ExternalMemoryBlockStore } from "../../src/index.ts";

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

const asc = (a: number, b: number): number => a - b;

test("MemoryBlockStore counts transfers, validates its API, and resets", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 32 });
  assert.equal(store.blockSize, 4);
  assert.equal(store.memorySize, 32);
  assert.equal(store.reads, 0);
  assert.equal(store.writes, 0);
  assert.equal(store.pageCount, 0);

  const first = store.allocate();
  const second = store.allocate();
  assert.deepEqual([first, second], [0, 1]);
  store.write(first, new Uint8Array([1, 2, 3]).buffer);
  assert.equal(store.writes, 1);
  assert.equal(store.reads, 0);
  assert.deepEqual(new Uint8Array(store.read(first)).slice(0, 3), new Uint8Array([1, 2, 3]));
  assert.equal(store.reads, 1);
  assert.equal(store.blockTransfers, 2);

  assert.throws(() => store.read(99), RangeError);
  assert.throws(() => store.write(99, new ArrayBuffer(1)), RangeError);
  assert.throws(() => store.write(first, new ArrayBuffer(65)), RangeError);
  assert.throws(() => new MemoryBlockStore({ blockSize: 0 }), RangeError);
  assert.throws(
    () => new MemoryBlockStore({ blockSize: 8, memorySize: 4 }),
    RangeError,
  );
  store.free(second);
  assert.equal(store.pageCount, 1);
  assert.throws(() => store.free(second), RangeError);
  store.resetCounters();
  assert.equal(store.blockTransfers, 0);
  assert.equal(ExternalMemoryBlockStore, MemoryBlockStore);
});

test("BufferTree differential-tests buffered inserts, deletes, queries, and ranges", async () => {
  for (const [blockSize, memorySize] of [[4, 16], [8, 32], [16, 64]] as const) {
    const store = new MemoryBlockStore({ blockSize, memorySize });
    const tree = new BufferTree<number, number>(asc, { store });
    const reference = new Map<number, number>();
    const random = seeded(0x34_0001 + blockSize);
    for (let step = 0; step < 1200; step++) {
      const key = randomInt(random, 0, 120);
      if (random() < 0.65) {
        const value = randomInt(random, 0, 1_000_000);
        tree.insert(key, value);
        reference.set(key, value);
      } else {
        tree.delete(key);
        reference.delete(key);
      }
      if (step % 97 === 0) {
        const probe = randomInt(random, 0, 130);
        assert.equal(await tree.query(probe), reference.get(probe));
        const lo = randomInt(random, 0, 100);
        const hi = lo + randomInt(random, 0, 30);
        const expected: Array<[number, number]> = [...reference.entries()]
          .filter(([key]) => key >= lo && key <= hi)
          .sort((a, b) => a[0] - b[0]);
        assert.deepEqual(await tree.rangeQuery(lo, hi), expected);
      }
    }
    assert.equal(tree.size, reference.size);
    assert.deepEqual(
      await tree.rangeQuery(-1, 1_000),
      [...reference.entries()].sort((a, b) => a[0] - b[0]),
    );
    assert.equal(tree.validate(), true);
    assert.ok(store.reads + store.writes > 0);
  }
});

test("BufferTree applies same-key operations in insertion order and supports minimum", async () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, string>(asc, { store });
  tree.insert(2, "first");
  tree.insert(1, "one");
  tree.insert(2, "second");
  assert.equal(await tree.query(2), "second");
  tree.delete(2);
  tree.insert(2, "third");
  assert.equal(await tree.query(2), "third");
  assert.deepEqual(tree.minimum(), [1, "one"]);
  tree.delete(1);
  assert.deepEqual(tree.minimum(), [2, "third"]);
  assert.equal(tree.validate(), true);
});

test("BufferTree detects a corrupted leaf order", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 8 });
  const tree = new BufferTree<number, number>(asc, { store });
  for (const key of [1, 2, 3]) {
    tree.insert(key, key * 10);
  }
  tree.flush();
  const raw = tree as unknown as {
    _root: { leaf: boolean; entries: Array<[number, number]> };
  };
  assert.equal(raw._root.leaf, true);
  raw._root.entries.reverse();
  assert.match(String(tree.validate()), /ordered/);
});

test("BufferTree transfer counts fall as the block size grows", () => {
  const transfers: number[] = [];
  for (const blockSize of [4, 16, 64]) {
    const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 8 });
    const tree = new BufferTree<number, number>(asc, { store });
    for (let key = 0; key < 2000; key++) {
      tree.insert(key, key);
    }
    tree.flush();
    transfers.push(store.blockTransfers);
    assert.equal(tree.validate(), true);
  }
  for (let index = 1; index < transfers.length; index++) {
    assert.ok(
      (transfers[index] as number) < (transfers[index - 1] as number),
      `expected fewer transfers at a larger B, got ${transfers.join(", ")}`,
    );
  }
});

test("ExternalPriorityQueue pops in order with stable duplicates", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const queue = new ExternalPriorityQueue<number>(asc, { store });
  assert.equal(queue.size, 0);
  assert.equal(queue.peek(), undefined);
  assert.equal(queue.pop(), undefined);
  for (const value of [5, 3, 9, 3, 1]) {
    queue.push(value);
  }
  assert.equal(queue.size, 5);
  assert.equal(queue.peek(), 1);
  const popped: number[] = [];
  while (queue.size > 0) {
    popped.push(queue.pop() as number);
  }
  assert.deepEqual(popped, [1, 3, 3, 5, 9]);
  assert.equal(queue.validate(), true);
  assert.ok(store.reads + store.writes > 0);
});

test("ExternalIntervalTree differential-tests stabbing and deletion", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const index = new ExternalIntervalTree<string>({ store });
  const reference: Array<{
    lo: number;
    hi: number;
    value: string;
    seq: number;
  }> = [];
  let serial = 0;
  const random = seeded(0x34_0002);

  for (let step = 0; step < 600; step++) {
    const lo = randomInt(random, 0, 80);
    const hi = lo + randomInt(random, 0, 20);
    if (random() < 0.65) {
      const value = `v${serial}`;
      index.insert(lo, hi, value);
      reference.push({ lo, hi, value, seq: serial++ });
    } else if (reference.length > 0) {
      const target = reference[randomInt(random, 0, reference.length - 1)] as {
        lo: number;
        hi: number;
        value: string;
      };
      const expected = reference.find(
        (entry) => entry.lo === target.lo && entry.hi === target.hi,
      ) as (typeof reference)[number];
      assert.equal(index.delete(target.lo, target.hi), expected !== undefined);
      reference.splice(reference.indexOf(expected), 1);
    }
    if (step % 37 === 0) {
      const point = randomInt(random, -5, 100);
      const expected = reference
        .filter((entry) => entry.lo <= point && point <= entry.hi)
        .sort((a, b) => a.seq - b.seq)
        .map((entry) => entry.value);
      assert.deepEqual(index.stab(point), expected);
    }
  }
  assert.equal(index.size, reference.length);
  assert.equal(index.validate(), true);
  assert.ok(store.reads + store.writes > 0);
});

test("ExternalIntervalTree deletes the earliest matching duplicate", () => {
  const store = new MemoryBlockStore({ blockSize: 8, memorySize: 32 });
  const index = new ExternalIntervalTree<string>({ store });
  index.insert(1, 5, "a");
  index.insert(1, 5, "b");
  index.insert(1, 5, "a");
  assert.equal(index.delete(1, 5), true);
  assert.deepEqual(index.stab(3), ["b", "a"]);
  assert.equal(index.delete(1, 5, "a"), true);
  assert.deepEqual(index.stab(3), ["b"]);
  assert.equal(index.delete(1, 5, "missing"), false);
  assert.equal(index.validate(), true);
});

test("external indexes detect cached bounds and underfull leaves", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const index = new ExternalIntervalTree<number>({ store });
  for (let value = 0; value < 60; value++) {
    index.insert(value, value + 10, value);
  }
  assert.equal(index.validate(), true);
  const raw = index as unknown as {
    _tree: {
      _root: {
        leaf: boolean;
        children: Array<{
          leaf: boolean;
          entries: Array<{ key: number }>;
          children: unknown[];
          maxAux: number;
        }>;
      };
    };
  };
  let leaf = raw._tree._root.children[0] as {
    leaf: boolean;
    entries: Array<{ key: number }>;
    children: unknown[];
    maxAux: number;
  };
  while (!leaf.leaf) {
    leaf = leaf.children[0] as typeof leaf;
  }
  const savedAux = leaf.maxAux;
  leaf.maxAux = savedAux + 1;
  assert.match(String(index.validate()), /cached/);
  leaf.maxAux = savedAux;
  assert.equal(index.validate(), true);

  const savedEntries = leaf.entries;
  leaf.entries = [];
  assert.match(String(index.validate()), /underfull/);
  leaf.entries = savedEntries;
  assert.equal(index.validate(), true);
});

test("ExternalPrioritySearchTree differential-tests three-sided queries", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const index = new ExternalPrioritySearchTree<string>({ store });
  const reference: Array<{
    x: number;
    y: number;
    value: string;
    seq: number;
  }> = [];
  let serial = 0;
  const random = seeded(0x34_0003);

  for (let step = 0; step < 600; step++) {
    const x = randomInt(random, 0, 60);
    const y = randomInt(random, 0, 40);
    if (random() < 0.68) {
      const value = `p${serial}`;
      index.insert(x, y, value);
      reference.push({ x, y, value, seq: serial++ });
    } else {
      const expected = reference.find((entry) => entry.x === x && entry.y === y);
      assert.equal(index.delete(x, y), expected !== undefined);
      if (expected !== undefined) {
        reference.splice(reference.indexOf(expected), 1);
      }
    }
    if (step % 41 === 0) {
      const xMin = randomInt(random, 0, 50);
      const xMax = xMin + randomInt(random, 0, 20);
      const yMax = randomInt(random, 0, 45);
      const expected = reference
        .filter(
          (entry) =>
            entry.x >= xMin && entry.x <= xMax && entry.y <= yMax,
        )
        .sort((a, b) => a.seq - b.seq)
        .map((entry) => entry.value);
      assert.deepEqual(index.query3Sided(xMin, xMax, yMax), expected);
    }
  }
  assert.equal(index.size, reference.length);
  assert.equal(index.validate(), true);
  assert.ok(store.reads + store.writes > 0);
});

test("externalSort matches a stable Array.prototype.sort beyond memory", () => {
  const random = seeded(0x34_0004);
  const cases: number[][] = [[], [1], [2, 1], [3, 1, 2, 1, 3]];
  for (const size of [20, 100, 1000]) {
    cases.push(Array.from({ length: size }, () => randomInt(random, -50, 50)));
    cases.push(Array.from({ length: size }, (_, index) => size - index));
    cases.push(Array.from({ length: size }, (_, index) => index));
  }
  for (const input of cases) {
    const store = new MemoryBlockStore({ blockSize: 8, memorySize: 32 });
    const expected = input
      .map((value, index) => ({ value, index }))
      .sort((a, b) => a.value - b.value || a.index - b.index)
      .map((entry) => entry.value);
    const sorted = externalSort(input, asc, { store });
    assert.deepEqual(sorted, expected);
    if (input.length > 0) {
      assert.ok(store.reads + store.writes > 0);
    }
  }
});

test("external failures are explicit", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, number>(asc, { store });
  assert.throws(() => tree.insert(undefined as unknown as number, 1), TypeError);
  assert.throws(() => tree.insert(1, undefined as unknown as number), TypeError);
  const interval = new ExternalIntervalTree<number>({ store });
  assert.throws(() => interval.insert(5, 2, 1), RangeError);
  assert.throws(() => interval.stab(Number.NaN), TypeError);
  const points = new ExternalPrioritySearchTree<number>({ store });
  assert.throws(() => points.insert(Number.POSITIVE_INFINITY, 0, 1), TypeError);
  assert.throws(() => new MemoryBlockStore({ blockSize: 1.5 }), TypeError);
});
