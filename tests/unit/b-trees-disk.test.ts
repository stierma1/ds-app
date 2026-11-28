import test from "node:test";
import assert from "node:assert/strict";
import {
  BPlusTree,
  BStarTree,
  BTree,
  MemoryBlockStore,
  MemoryPageStore,
  DiskPageStore,
  PromiseBTree,
  TwoThreeFourTree,
} from "../../src/index.ts";
import type { BTree as BTreeContract } from "../../src/b-trees/types.ts";

const asc = (a: number, b: number): number => a - b;

interface Variant {
  name: string;
  create(order?: number): BTreeContract<number, string>;
}

const variants: Variant[] = [
  {
    name: "BTree",
    create: (order = 5) => new BTree<number, string>({ order, compare: asc }),
  },
  {
    name: "BPlusTree",
    create: (order = 5) => new BPlusTree<number, string>({ order, compare: asc }),
  },
  {
    name: "BStarTree",
    create: (order = 5) => new BStarTree<number, string>({ order, compare: asc }),
  },
  {
    name: "TwoThreeFourTree",
    create: () => new TwoThreeFourTree<number, string>(asc),
  },
];

function loaded(variant: Variant, count = 300): BTreeContract<number, string> {
  const tree = variant.create();
  for (let key = 0; key < count; key++) {
    tree.set(key, `v${key}`);
  }
  assert.equal(tree.validate(), true);
  return tree;
}

test("MemoryBlockStore counts reads and writes and validates its API", () => {
  const store = new MemoryPageStore({ blockSize: 16, memorySize: 64 });
  assert.equal(store.blockSize, 16);
  assert.equal(store.memorySize, 64);
  assert.equal(store.pageCount, 0);
  assert.equal(store.blockTransfers, 0);

  const first = store.allocate();
  const second = store.allocate();
  assert.deepEqual([first, second], [0, 1]);
  assert.equal(store.pageCount, 2);
  assert.throws(() => store.read(9), RangeError);

  const data = new Uint8Array([1, 2, 3, 4]).buffer;
  store.write(first, data);
  assert.equal(store.writes, 1);
  assert.equal(store.reads, 0);
  assert.equal(store.blockTransfers, 1);
  assert.deepEqual(new Uint8Array(store.read(first)).slice(0, 4), new Uint8Array([1, 2, 3, 4]));
  assert.equal(store.reads, 1);
  assert.equal(store.blockTransfers, 2);

  assert.throws(() => store.write(second, new ArrayBuffer(17)), RangeError);
  assert.throws(
    () => new MemoryBlockStore({ blockSize: 0 }),
    RangeError,
  );
  assert.throws(
    () => new MemoryBlockStore({ blockSize: 8, memorySize: 4 }),
    RangeError,
  );
  assert.throws(
    () => new MemoryBlockStore({ latency: -1 }),
    RangeError,
  );

  store.free(second);
  assert.equal(store.pageCount, 1);
  assert.throws(() => store.free(second), RangeError);
  store.resetCounters();
  assert.equal(store.blockTransfers, 0);
  assert.equal(store.pageCount, 1);
  assert.equal(DiskPageStore, MemoryBlockStore);
});

test("MemoryBlockStore supports the asynchronous transfer API", async () => {
  const store = new MemoryBlockStore({ blockSize: 8, latency: 1 });
  const block = store.allocate();
  const data = new Uint8Array([9, 8, 7]).buffer;
  await store.writeAsync(block, data);
  assert.equal(store.writes, 1);
  const read = await store.readAsync(block);
  assert.deepEqual(new Uint8Array(read).slice(0, 3), new Uint8Array([9, 8, 7]));
  assert.equal(store.reads, 1);
  assert.equal(store.blockTransfers, 2);
});

for (const variant of variants) {
  test(`${variant.name} reports block transfers for point operations`, () => {
    const tree = loaded(variant);
    tree.resetPageCounters();
    assert.equal(tree.pageReads, 0);
    assert.equal(tree.pageWrites, 0);
    assert.equal(tree.blockTransfers, 0);

    assert.equal(tree.get(150), "v150");
    assert.equal(tree.pageReads, tree.height + 1);
    assert.equal(tree.pageWrites, 0);
    assert.equal(tree.blockTransfers, tree.pageReads);
    assert.deepEqual(tree.pageStats, {
      reads: tree.height + 1,
      writes: 0,
      blockTransfers: tree.height + 1,
    });

    tree.resetPageCounters();
    assert.equal(tree.has(299), true);
    assert.equal(tree.pageReads, tree.height + 1);
    assert.equal(tree.has(1000), false);
    assert.equal(tree.pageReads, 2 * (tree.height + 1));
    assert.equal(tree.pageWrites, 0);

    tree.resetPageCounters();
    tree.set(1000, "new");
    assert.equal(tree.pageReads, tree.height + 1);
    assert.ok(tree.pageWrites >= 1);
    assert.equal(
      tree.blockTransfers,
      tree.pageReads + tree.pageWrites,
    );

    tree.resetPageCounters();
    assert.equal(tree.delete(1000), true);
    assert.equal(tree.pageReads, tree.height + 1);
    assert.ok(tree.pageWrites >= 1);

    tree.resetPageCounters();
    assert.equal(tree.delete(1000), false);
    assert.equal(tree.pageReads, tree.height + 1);
    assert.equal(tree.pageWrites, 0);
  });

  test(`${variant.name} reports block transfers for ranges and snapshots`, () => {
    const tree = loaded(variant);
    tree.resetPageCounters();
    const range = [...tree.range(100, 200)];
    assert.equal(range.length, 101);
    assert.ok(tree.pageReads > 0);
    assert.ok(
      tree.pageReads < range.length * 2,
      `${tree.pageReads} page reads for ${range.length} entries`,
    );

    tree.resetPageCounters();
    const snapshot = tree.toArray();
    assert.equal(snapshot.length, 300);
    assert.ok(tree.pageReads > 0);
    assert.ok(tree.pageReads < snapshot.length);

    tree.resetPageCounters();
    assert.equal(tree.validate(), true);
    assert.equal(tree.pageReads, 0);
    assert.equal(tree.blockTransfers, 0);
  });

  test(`${variant.name} Promise API mirrors the synchronous container`, async () => {
    const tree = variant.create();
    const promise = tree.asPromise();
    assert.ok(promise instanceof PromiseBTree);
    assert.equal(await promise.set(5, "v5"), promise);
    await promise.set(2, "v2");
    await promise.set(8, "v8");
    assert.equal(await promise.size, tree.size);
    assert.equal(await promise.get(5), "v5");
    assert.equal(await promise.has(8), true);
    assert.deepEqual(await promise.keys(), [2, 5, 8]);
    assert.deepEqual(await promise.range(3, 8), [
      [5, "v5"],
      [8, "v8"],
    ]);
    assert.equal(await promise.indexOf(5), 1);
    assert.deepEqual(await promise.at(0), [2, "v2"]);
    assert.deepEqual(await promise.min(), [2, "v2"]);
    assert.deepEqual(await promise.max(), [8, "v8"]);
    assert.equal(await promise.validate(), true);
    assert.equal((await promise.serialize()).length > 0, true);
    assert.equal(await tree.getAsync(5), "v5");
    await tree.setAsync(7, "v7");
    assert.equal(await tree.atAsync(2).then((entry) => entry?.[0]), 7);
    assert.deepEqual(await tree.entriesAsync(), [
      [2, "v2"],
      [5, "v5"],
      [7, "v7"],
      [8, "v8"],
    ]);
    assert.equal(await tree.deleteAsync(5), true);
    await tree.bulkLoadAsync([
      [1, "v1"],
      [3, "v3"],
    ]);
    assert.deepEqual(await tree.toArrayAsync(), [
      [1, "v1"],
      [3, "v3"],
    ]);
    await tree.clearAsync();
    assert.equal(await tree.isEmpty(), true);
    assert.equal(await tree.validateAsync(), true);
  });
}

test("larger orders lower the block-transfer cost of a lookup", () => {
  const narrow = new BTree<number, number>({ order: 4, compare: asc });
  const wide = new BTree<number, number>({ order: 32, compare: asc });
  for (let key = 0; key < 5000; key++) {
    narrow.set(key, key);
    wide.set(key, key);
  }
  narrow.resetPageCounters();
  wide.resetPageCounters();
  assert.equal(narrow.get(2500), 2500);
  assert.equal(wide.get(2500), 2500);
  assert.ok(wide.order > narrow.order);
  assert.ok(wide.height < narrow.height);
  assert.ok(wide.pageReads < narrow.pageReads);
  assert.equal(wide.pageReads, wide.height + 1);
});

test("B+ tree range scans transfer fewer blocks than entries", async () => {
  const tree = new BPlusTree<number, number>({ order: 8, compare: asc });
  for (let key = 0; key < 4000; key++) {
    tree.set(key, key);
  }
  tree.resetPageCounters();
  const rows = await tree.rangeAsync(500, 3500);
  assert.equal(rows.length, 3001);
  assert.ok(tree.pageReads > 0);
  assert.ok(
    tree.pageReads < rows.length / 3,
    `${tree.pageReads} page reads for ${rows.length} entries`,
  );
});
