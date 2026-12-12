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
import { BlockIO, decodeBlock, encodeBlock } from "../../src/external-memory/codec.ts";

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
  assert.throws(() => store.write(first, new Uint8Array([1]) as unknown as ArrayBuffer), TypeError);
  const capped = new MemoryBlockStore({ blockSize: 4, memorySize: 8, maxBlockBytes: 64 });
  const cappedBlock = capped.allocate();
  capped.write(cappedBlock, new ArrayBuffer(64));
  assert.throws(() => capped.write(cappedBlock, new ArrayBuffer(65)), RangeError);
  assert.throws(() => new MemoryBlockStore({ blockSize: 4, maxBlockBytes: 0 }), RangeError);
  const peekReads = store.reads;
  assert.deepEqual(new Uint8Array(store.peek(first)).slice(0, 3), new Uint8Array([1, 2, 3]));
  assert.equal(store.reads, peekReads, "peek does not count a transfer");
  assert.throws(() => new MemoryBlockStore({ blockSize: 0 }), RangeError);
  assert.throws(
    () => new MemoryBlockStore({ blockSize: 8, memorySize: 4 }),
    RangeError,
  );
  store.free(second);
  assert.equal(store.pageCount, 1);
  assert.throws(() => store.free(second), RangeError);
  assert.equal(store.allocate(), second, "freed ids are reused");
  store.free(second);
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

/** Rewrites one stored block through the store, transforming its decoded image. */
function rewriteBlock(
  store: MemoryBlockStore,
  block: number,
  change: (image: { tag: string; next: number; meta: unknown; items: unknown[] }) => void,
): void {
  const io = new BlockIO(store);
  const image = { ...io.peek(block) };
  image.items = image.items.slice();
  change(image);
  store.write(block, encodeBlock([image.tag, image.next, image.meta, image.items], true));
}

/** Ids of the allocated blocks whose tag is `tag`. */
function blocksTagged(store: MemoryBlockStore, tag: string): number[] {
  const found: number[] = [];
  for (let id = 0; id < 10_000; id++) {
    try {
      const decoded = decodeBlock(store.peek(id)) as unknown[];
      if (decoded[0] === tag) found.push(id);
    } catch {
      // unallocated or unwritten
    }
  }
  return found;
}

test("BufferTree detects a corrupted leaf order", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 8 });
  const tree = new BufferTree<number, number>(asc, { store });
  for (const key of [1, 2, 3]) {
    tree.insert(key, key * 10);
  }
  tree.flush();
  assert.equal(tree.validate(), true);
  const [leaf] = blocksTagged(store, "L");
  rewriteBlock(store, leaf as number, (image) => image.items.reverse());
  assert.match(String(tree.validate()), /ordered/);
});

test("BUG: BufferTree.validate detects an out-of-order buffer and a hidden underfull node", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, number>(asc, { store });
  for (let key = 0; key < 8; key++) tree.insert(key, key);
  const buffers = blocksTagged(store, "U");
  assert.ok(buffers.length > 0, "operations are buffered on disk");
  rewriteBlock(store, buffers[0] as number, (image) => image.items.reverse());
  assert.match(String(tree.validate()), /out of order/);

  const second = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const other = new BufferTree<number, number>(asc, { store: second });
  for (let key = 0; key < 200; key++) other.insert(key, key);
  other.flush();
  assert.equal(other.validate(), true);
  const [leaf] = blocksTagged(second, "L");
  rewriteBlock(second, leaf as number, (image) => {
    image.items = [];
  });
  assert.match(String(other.validate()), /underfull/);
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
  // Node records cache each child's weight (item index 4).
  const [node] = blocksTagged(store, "AN");
  const io = new BlockIO(store);
  const original = io.peek(node as number);
  rewriteBlock(store, node as number, (image) => {
    const kid = (image.items[0] as unknown[]).slice();
    kid[4] = (kid[4] as number) + 1;
    image.items[0] = kid;
  });
  assert.match(String(index.validate()), /cached/);
  store.write(node as number, encodeBlock([original.tag, original.next, original.meta, original.items], true));
  assert.equal(index.validate(), true);

  // A non-root leaf of the (lo, hi, seq) index emptied behind the tree's back.
  const leaves = blocksTagged(store, "AXL");
  assert.ok(leaves.length > 1);
  rewriteBlock(store, leaves[1] as number, (image) => {
    image.items = [];
  });
  assert.match(String(index.validate()), /underfull/);

  const pointStore = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const points = new ExternalPrioritySearchTree<number>({ store: pointStore });
  for (let value = 0; value < 120; value++) points.insert(value, (value * 7) % 13, value);
  assert.equal(points.validate(), true);
  const [pointNode] = blocksTagged(pointStore, "PN");
  rewriteBlock(pointStore, pointNode as number, (image) => {
    const kid = (image.items[0] as unknown[]).slice();
    kid[13] = (kid[13] as number) + 1; // the child's below-count
    image.items[0] = kid;
  });
  assert.match(String(points.validate()), /cached|stale/);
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
    if (input.length > store.memorySize) {
      assert.ok(store.reads + store.writes > 0);
    } else {
      assert.equal(store.reads + store.writes, 0, "input that fits in memory is sorted in memory");
    }
    assert.equal(store.pageCount, 0);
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

// ---------------------------------------------------------------------------
// Phase 7 audit (Part 34) regression tests.
// ---------------------------------------------------------------------------

/** Overwrites every allocated block with an empty payload, through the store. */
function zeroAllBlocks(store: MemoryBlockStore): number {
  let zeroed = 0;
  for (let id = 0; id < 100_000 && zeroed < store.pageCount; id++) {
    try {
      store.write(id, new ArrayBuffer(0));
      zeroed++;
    } catch {
      // not allocated
    }
  }
  return zeroed;
}

function detectsCorruption(check: () => true | string): boolean {
  try {
    return check() !== true;
  } catch (error) {
    return error instanceof TypeError;
  }
}

test("BUG: structures keep their data in the BlockStore (zeroed blocks are detected)", () => {
  const make = (): MemoryBlockStore => new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  {
    const store = make();
    const tree = new BufferTree<number, number>(asc, { store });
    for (let key = 0; key < 200; key++) tree.insert(key, key);
    tree.flush();
    assert.ok(zeroAllBlocks(store) > 0);
    assert.ok(detectsCorruption(() => tree.validate()), "BufferTree");
  }
  {
    const store = make();
    const queue = new ExternalPriorityQueue<number>(asc, { store });
    for (let key = 0; key < 200; key++) queue.push((key * 37) % 200);
    queue.validate();
    assert.ok(zeroAllBlocks(store) > 0);
    assert.ok(detectsCorruption(() => queue.validate()), "ExternalPriorityQueue");
  }
  {
    const store = make();
    const index = new ExternalIntervalTree<number>({ store });
    for (let key = 0; key < 200; key++) index.insert(key, key + 3, key);
    assert.ok(zeroAllBlocks(store) > 0);
    assert.ok(detectsCorruption(() => index.validate()), "ExternalIntervalTree");
  }
  {
    const store = make();
    const index = new ExternalPrioritySearchTree<number>({ store });
    for (let key = 0; key < 200; key++) index.insert(key, key % 7, key);
    assert.ok(zeroAllBlocks(store) > 0);
    assert.ok(detectsCorruption(() => index.validate()), "ExternalPrioritySearchTree");
  }
});

test("BUG: externalSort writes its runs through the BlockStore and frees them", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  let payloadBytes = 0;
  let peakPages = 0;
  const write = store.write.bind(store);
  store.write = (block: number, data: ArrayBuffer): void => {
    payloadBytes += data.byteLength;
    write(block, data);
    peakPages = Math.max(peakPages, store.pageCount);
  };
  const input = Array.from({ length: 400 }, (_, index) => (index * 7919) % 400);
  const sorted = [...externalSort(input, asc, { store })];
  assert.deepEqual(sorted, [...input].sort(asc));
  assert.ok(payloadBytes > 400, `runs carried ${payloadBytes} payload bytes`);
  assert.ok(peakPages >= 400 / 4, `peak ${peakPages} blocks for 400 elements at B=4`);
  assert.equal(store.pageCount, 0, "every run block is freed");
});

test("BUG: removed nodes free their blocks", async () => {
  {
    const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
    const tree = new BufferTree<number, number>(asc, { store });
    for (let key = 0; key < 2000; key++) tree.insert(key, key);
    tree.flush();
    for (let key = 0; key < 2000; key++) tree.delete(key);
    tree.flush();
    assert.equal(tree.size, 0);
    assert.ok(store.pageCount <= 4, `BufferTree holds ${store.pageCount} blocks when empty`);
    assert.equal(tree.validate(), true);
  }
  {
    const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
    const index = new ExternalIntervalTree<number>({ store });
    for (let key = 0; key < 500; key++) index.insert(key, key + 1, key);
    for (let key = 0; key < 500; key++) assert.equal(index.delete(key, key + 1), true);
    assert.equal(index.size, 0);
    assert.ok(store.pageCount <= 2, `ExternalIntervalTree holds ${store.pageCount} blocks when empty`);
    assert.equal(index.validate(), true);
  }
});

test("BUG: ExternalPriorityQueue pop is O((1/B) log_{M/B}(n/B)) amortized", () => {
  const blockSize = 32;
  const memorySize = 512;
  const n = 8000;
  const store = new MemoryBlockStore({ blockSize, memorySize });
  const queue = new ExternalPriorityQueue<number>(asc, { store });
  for (let index = 0; index < n; index++) queue.push((index * 7919) % n);
  const before = store.blockTransfers;
  for (let index = 0; index < n; index++) assert.equal(queue.pop(), index);
  const popTransfers = store.blockTransfers - before;
  const levels = Math.max(1, Math.ceil(Math.log(n / blockSize) / Math.log(memorySize / blockSize)));
  const bound = 12 * (n / blockSize) * levels;
  assert.ok(popTransfers <= bound, `pops cost ${popTransfers} transfers, bound ${bound}`);
  assert.equal(queue.validate(), true);
});

test("BUG: BufferTree batched queries stay within the update bound", async () => {
  const blockSize = 16;
  const memorySize = 256;
  const n = 4000;
  const store = new MemoryBlockStore({ blockSize, memorySize });
  const tree = new BufferTree<number, number>(asc, { store });
  const pending: Array<Promise<number | undefined>> = [];
  for (let key = 0; key < n; key++) {
    tree.insert(key, key * 2);
    pending.push(tree.query(key >> 1));
  }
  const answers = await Promise.all(pending);
  answers.forEach((answer, index) => assert.equal(answer, (index >> 1) * 2));
  const levels = Math.max(1, Math.ceil(Math.log((2 * n) / blockSize) / Math.log(memorySize / blockSize)));
  const bound = 16 * ((2 * n) / blockSize) * levels;
  assert.ok(store.blockTransfers <= bound, `${store.blockTransfers} transfers, bound ${bound}`);
});

test("BUG: validate() does not change the transfer counters of a flushed structure", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, number>(asc, { store });
  for (let key = 0; key < 300; key++) tree.insert(key, key);
  tree.flush();
  const index = new ExternalIntervalTree<number>({ store });
  for (let key = 0; key < 300; key++) index.insert(key, key + 2, key);
  const reads = store.reads;
  const writes = store.writes;
  assert.equal(tree.validate(), true);
  assert.equal(index.validate(), true);
  assert.equal(store.reads, reads);
  assert.equal(store.writes, writes);
});

test("BUG: MemoryBlockStore requires memorySize >= 2 * blockSize", () => {
  assert.throws(() => new MemoryBlockStore({ blockSize: 8, memorySize: 8 }), RangeError);
  assert.throws(() => new MemoryBlockStore({ blockSize: 8, memorySize: 15 }), RangeError);
  assert.doesNotThrow(() => new MemoryBlockStore({ blockSize: 8, memorySize: 16 }));
});

test("BUG: trees stay logarithmic at B = 2, M = 2B on monotone input", () => {
  const n = 3000;
  const levels = Math.ceil(Math.log2(n));
  for (const descending of [false, true]) {
    const store = new MemoryBlockStore({ blockSize: 2, memorySize: 4 });
    const index = new ExternalIntervalTree<number>({ store });
    for (let step = 0; step < n; step++) {
      const lo = descending ? n - step : step;
      index.insert(lo, lo, step);
    }
    const before = store.reads;
    assert.equal(index.stab(descending ? 1 : n - 1).length, 1);
    assert.ok(store.reads - before <= 2 * levels, `stab read ${store.reads - before} blocks`);
    assert.equal(index.validate(), true);

    const treeStore = new MemoryBlockStore({ blockSize: 2, memorySize: 4 });
    const tree = new BufferTree<number, number>(asc, { store: treeStore });
    for (let step = 0; step < n; step++) tree.insert(descending ? n - step : step, step);
    tree.flush();
    const perOp = treeStore.blockTransfers / n;
    assert.ok(perOp <= 4 * levels, `BufferTree paid ${perOp.toFixed(1)} transfers per insert`);
    assert.equal(tree.validate(), true);
  }
});

test("block payloads round-trip plain data and reject what cannot be stored", async () => {
  const sample = { a: [1, -0, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 40, 0.5], b: "ünï", c: null, d: true, e: 12n, f: new Date(5) };
  const decoded = decodeBlock(encodeBlock(sample)) as typeof sample;
  assert.ok(Object.is(decoded.a[1], -0));
  assert.ok(Number.isNaN(decoded.a[2]));
  assert.deepEqual(decoded, sample);
  assert.throws(() => decodeBlock(new ArrayBuffer(0)), TypeError);
  assert.throws(() => decodeBlock(new Uint8Array([0xb7, 1, 0, 0, 0, 9, 3]).buffer), TypeError);

  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, unknown>(asc, { store });
  const cyclic: Record<string, unknown> = {};
  cyclic.self = cyclic;
  for (const bad of [() => 1, Symbol("s"), new Map(), cyclic, [undefined], { x: undefined }, [1, , 2]]) {
    assert.throws(() => tree.insert(1, bad), TypeError);
  }
  const defaultOrdered = new BufferTree<unknown, number>({ store: new MemoryBlockStore({ blockSize: 4, memorySize: 16 }) });
  defaultOrdered.insert(1, 1);
  assert.throws(() => defaultOrdered.insert({}, 1), TypeError, "default comparator rejects objects up front");
  assert.throws(() => defaultOrdered.insert("mixed", 1), TypeError, "mixed key types are rejected up front");
  tree.insert(1, { nested: [new Date(7), "x"] });
  assert.deepEqual(await tree.query(1), { nested: [new Date(7), "x"] });
  const queue = new ExternalPriorityQueue<unknown>(() => 0, { store: new MemoryBlockStore({ blockSize: 4, memorySize: 16 }) });
  assert.throws(() => queue.push(() => 1), TypeError);
  const index = new ExternalIntervalTree<unknown>({ store: new MemoryBlockStore({ blockSize: 4, memorySize: 16 }) });
  assert.throws(() => index.insert(1, 2, new Set()), TypeError);
  index.insert(1, 2, { id: 1 });
  assert.equal(index.delete(1, 2, { id: 2 }), false);
  assert.equal(index.delete(1, 2, { id: 1 }), true, "values match structurally");
  const pagesBefore = store.pageCount;
  const spill = Array.from({ length: 40 }, (_, index) => index) as unknown[];
  spill.push(() => 2);
  assert.throws(() => externalSort(spill as number[], asc, { store }), TypeError);
  assert.equal(store.pageCount, pagesBefore, "a rejected sort frees its runs");
});

test("external structures reject blocks with more than B items and short memories", () => {
  const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
  const tree = new BufferTree<number, number>(asc, { store });
  for (let key = 0; key < 40; key++) tree.insert(key, key);
  tree.flush();
  const [leaf] = blocksTagged(store, "L");
  rewriteBlock(store, leaf as number, (image) => {
    image.items = [[100, 1], [101, 1], [102, 1], [103, 1], [104, 1]];
  });
  assert.match(String(tree.validate()), /more than B items/);
  assert.throws(() => new BlockIO(store).write(leaf as number, "L", -1, null, [1, 2, 3, 4, 5]), Error);

  const shortStore = {
    blockSize: 8,
    memorySize: 8,
    reads: 0,
    writes: 0,
    allocate: () => 0,
    read: () => new ArrayBuffer(0),
    write: () => undefined,
    free: () => undefined,
  };
  assert.throws(() => new BufferTree<number, number>(asc, { store: shortStore }), RangeError);
  assert.throws(() => new ExternalIntervalTree<number>(shortStore), RangeError);
  assert.throws(() => externalSort([1], asc, shortStore), RangeError);
});

test("externalSort frees every block when the comparator throws, and stays stable", () => {
  const store = new MemoryBlockStore({ blockSize: 2, memorySize: 4 });
  const input = Array.from({ length: 60 }, (_, index) => ({ key: (index * 7) % 5, index }));
  let calls = 0;
  assert.throws(
    () =>
      externalSort(input, (a, b) => {
        if (++calls === 150) throw new Error("boom");
        return a.key - b.key;
      }, { store }),
    /boom/,
  );
  assert.equal(store.pageCount, 0);
  const sorted = externalSort(input, (a, b) => a.key - b.key, { store });
  assert.deepEqual(sorted, [...input].sort((a, b) => a.key - b.key));
  assert.equal(store.pageCount, 0);
});

test("BufferTree applies buffered same-key operations in issue order and answers queries as of issue time", async () => {
  for (const [blockSize, memorySize] of [[1, 2], [2, 4], [4, 16]] as const) {
    const store = new MemoryBlockStore({ blockSize, memorySize });
    const tree = new BufferTree<number, string>(asc, { store });
    for (let key = 0; key < 50; key++) tree.insert(key, `v${key}`);
    const before = tree.query(7);
    tree.insert(7, "x");
    tree.delete(7);
    const afterDelete = tree.query(7);
    tree.insert(7, "y");
    const afterReinsert = tree.query(7);
    tree.delete(8);
    tree.insert(8, "z");
    const range = tree.rangeQuery(6, 9);
    tree.delete(9);
    assert.equal(await before, "v7");
    assert.equal(await afterDelete, undefined);
    assert.equal(await afterReinsert, "y");
    assert.deepEqual(await range, [[6, "v6"], [7, "y"], [8, "z"], [9, "v9"]]);
    assert.equal(await tree.query(9), undefined);
    tree.delete(1000);
    assert.equal(tree.size, 49);
    assert.equal(await tree.query(-5), undefined);
    assert.deepEqual(await tree.rangeQuery(10, 5), []);
    assert.equal(tree.validate(), true);
  }
});

test("BufferTree resolves pending queries without an explicit flush", async () => {
  const store = new MemoryBlockStore({ blockSize: 8, memorySize: 64 });
  const tree = new BufferTree<number, number>(asc, { store });
  tree.insert(1, 10);
  assert.equal(await tree.query(1), 10);
  const empty = new BufferTree<number, number>(asc, { store: new MemoryBlockStore({ blockSize: 8, memorySize: 64 }) });
  assert.equal(await empty.query(3), undefined);
  assert.deepEqual(await empty.rangeQuery(0, 9), []);
  assert.equal(empty.size, 0);
  assert.equal(empty.minimum(), undefined);
  assert.equal(empty.takeMinimum(), undefined);
});

test("ExternalPriorityQueue serves pushes smaller than its in-memory minimum buffer", () => {
  const store = new MemoryBlockStore({ blockSize: 2, memorySize: 8 });
  const queue = new ExternalPriorityQueue<number>(asc, { store });
  for (let value = 100; value < 140; value++) queue.push(value);
  assert.equal(queue.pop(), 100);
  queue.push(5);
  queue.push(101.5);
  queue.push(5);
  assert.equal(queue.peek(), 5);
  assert.deepEqual([queue.pop(), queue.pop(), queue.pop(), queue.pop()], [5, 5, 101, 101.5]);
  assert.equal(queue.validate(), true);
  assert.equal(queue.size, 38);
});

test("buffer tree and priority queue match in-memory references (small B and M)", async () => {
  for (let seed = 1; seed <= 24; seed++) {
    const random = seeded(0x34_1000 + seed);
    const blockSize = randomInt(random, 1, 4);
    const memorySize = blockSize * randomInt(random, 2, 4);
    const store = new MemoryBlockStore({ blockSize, memorySize });
    const tree = new BufferTree<number, number>(asc, { store });
    const reference = new Map<number, number>();
    const checks: Array<[Promise<unknown>, unknown]> = [];
    const span = randomInt(random, 5, 80);
    for (let step = 0; step < 300; step++) {
      const roll = random();
      const key = randomInt(random, 0, span);
      if (roll < 0.45) {
        tree.insert(key, step);
        reference.set(key, step);
      } else if (roll < 0.8) {
        tree.delete(key);
        reference.delete(key);
      } else if (roll < 0.9) {
        checks.push([tree.query(key), reference.get(key)]);
      } else if (roll < 0.97) {
        const hi = key + randomInt(random, 0, 20);
        checks.push([
          tree.rangeQuery(key, hi),
          [...reference.entries()].filter(([k]) => k >= key && k <= hi).sort((a, b) => a[0] - b[0]),
        ]);
      } else {
        assert.equal(tree.validate(), true);
      }
    }
    for (const [promise, expected] of checks) assert.deepEqual(await promise, expected);
    assert.equal(tree.size, reference.size);
    assert.equal(tree.validate(), true);

    const queue = new ExternalPriorityQueue<number>(asc, { store: new MemoryBlockStore({ blockSize, memorySize }) });
    const pending: number[] = [];
    for (let step = 0; step < 300; step++) {
      if (random() < 0.55) {
        const value = randomInt(random, 0, span);
        queue.push(value);
        pending.push(value);
      } else {
        pending.sort(asc);
        assert.equal(queue.pop(), pending.shift());
      }
    }
    assert.equal(queue.validate(), true);
    assert.equal(queue.size, pending.length);
  }
});

test("transfer counts follow the sorting bound as n, B, and M vary", () => {
  const bound = (n: number, blockSize: number, memorySize: number): number =>
    (n / blockSize) * Math.max(1, Math.log(n / blockSize) / Math.log(memorySize / blockSize));
  for (const [blockSize, memorySize] of [[8, 64], [8, 512], [32, 512], [32, 4096]] as const) {
    for (const n of [4000, 16000]) {
      const keys = Array.from({ length: n }, (_, index) => (index * 7919 + 13) % n);
      const treeStore = new MemoryBlockStore({ blockSize, memorySize });
      const tree = new BufferTree<number, number>(asc, { store: treeStore });
      for (const key of keys) tree.insert(key, key);
      tree.flush();
      const treeRatio = treeStore.blockTransfers / bound(n, blockSize, memorySize);
      assert.ok(treeRatio < 12, `BufferTree n=${n} B=${blockSize} M=${memorySize}: ${treeRatio.toFixed(2)}x`);
      const sortStore = new MemoryBlockStore({ blockSize, memorySize });
      externalSort(keys, asc, { store: sortStore });
      const sortRatio = sortStore.blockTransfers / bound(n, blockSize, memorySize);
      assert.ok(sortRatio < 3, `externalSort n=${n} B=${blockSize} M=${memorySize}: ${sortRatio.toFixed(2)}x`);
      assert.ok(treeStore.pageCount <= 4 * Math.ceil(n / blockSize) + 8, `space ${treeStore.pageCount} blocks`);
    }
  }
});

// ---------------------------------------------------------------------------
// Arge–Vitter interval tree and Arge–Samoladas–Vitter priority search tree:
// measured I/O bounds, space, small B, and differential fuzzing.
// ---------------------------------------------------------------------------

const logB = (n: number, blockSize: number): number => Math.max(1, Math.log(n) / Math.log(blockSize));

test("ExternalIntervalTree stab reads O(log_B n + k/B) blocks even when results are scattered", () => {
  for (const blockSize of [8, 16, 64]) {
    const n = blockSize === 64 ? 2000 : 1000;
    const layouts: Array<[string, (i: number) => [number, number]]> = [
      // One long interval per B consecutive left endpoints: spread over every leaf.
      ["scattered", (i) => [i, i % blockSize === 0 ? 1e9 : i + 0.5]],
      ["clustered", (i) => [i, i < n / blockSize ? 1e9 : i + 0.5]],
      ["nested", (i) => [i, 2 * n - i]],
      ["random", (i) => [(i * 7919) % n, ((i * 7919) % n) + ((i * 104729) % (n / 2))]],
    ];
    for (const [name, make] of layouts) {
      const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 4 });
      const index = new ExternalIntervalTree<number>({ store });
      for (let i = 0; i < n; i++) {
        const [lo, hi] = make(i);
        index.insert(lo, hi, i);
      }
      for (const point of [n + 1, n / 2 + 0.25, n / 3, -1]) {
        const before = store.reads;
        const k = index.stab(point).length;
        const reads = store.reads - before;
        const bound = 4 * (logB(n, blockSize) + k / blockSize);
        assert.ok(reads <= bound, `${name} B=${blockSize} stab(${point}): ${reads} reads for k=${k}, bound ${bound.toFixed(1)}`);
      }
    }
  }
});

test("ExternalIntervalTree updates are O(log_B n) amortized and space stays O(n/B)", () => {
  for (const blockSize of [4, 16, 64]) {
    const n = 1500;
    const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 4 });
    const index = new ExternalIntervalTree<number>({ store });
    const random = seeded(0x34_00a0 + blockSize);
    const made: Array<[number, number]> = [];
    let before = store.blockTransfers;
    for (let i = 0; i < n; i++) {
      const lo = randomInt(random, 0, n);
      const hi = random() < 0.3 ? lo : lo + randomInt(random, 0, random() < 0.5 ? 20 : n);
      index.insert(lo, hi, i);
      made.push([lo, hi]);
    }
    const insertCost = (store.blockTransfers - before) / n;
    assert.ok(insertCost <= 20 * logB(n, blockSize), `B=${blockSize}: ${insertCost.toFixed(1)} transfers per insert`);
    assert.ok(store.pageCount <= 16 * (n / blockSize) + 16, `B=${blockSize}: ${store.pageCount} blocks for ${n} intervals`);
    before = store.blockTransfers;
    let deleted = 0;
    for (let i = 0; i < n; i++) {
      if (i % 4 === 0) continue;
      const [lo, hi] = made[i] as [number, number];
      assert.equal(index.delete(lo, hi), true);
      deleted++;
    }
    const deleteCost = (store.blockTransfers - before) / deleted;
    assert.ok(deleteCost <= 20 * logB(n, blockSize), `B=${blockSize}: ${deleteCost.toFixed(1)} transfers per delete`);
    assert.ok(store.pageCount <= 32 * (index.size / blockSize) + 16, `B=${blockSize}: ${store.pageCount} blocks for ${index.size} intervals`);
    assert.equal(index.validate(), true);
  }
});

test("ExternalPrioritySearchTree three-sided queries read O(log_B n + k/B) blocks even when results are scattered", () => {
  for (const blockSize of [4, 16, 64]) {
    const n = blockSize === 64 ? 2000 : 1000;
    const layouts: Array<[string, (i: number) => [number, number]]> = [
      ["scattered", (i) => [i, i % blockSize === 0 ? 0 : 10]],
      ["staircase", (i) => [i, n - i]],
      ["random", (i) => [(i * 7919) % n, (i * 104729) % n]],
    ];
    for (const [name, make] of layouts) {
      const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 4 });
      const index = new ExternalPrioritySearchTree<number>({ store });
      for (let i = 0; i < n; i++) {
        const [x, y] = make(i);
        index.insert(x, y, i);
      }
      for (const [xMin, xMax, yMax] of [[0, n, 5], [n / 4, n / 2, n / 10], [0, n, n], [n / 2, n / 2 + 3, n], [0, n, -1]]) {
        const before = store.reads;
        const k = index.query3Sided(xMin as number, xMax as number, yMax as number).length;
        const reads = store.reads - before;
        const bound = 10 * (logB(n, blockSize) + k / blockSize);
        assert.ok(reads <= bound, `${name} B=${blockSize} query(${xMin}, ${xMax}, ${yMax}): ${reads} reads for k=${k}, bound ${bound.toFixed(1)}`);
      }
    }
  }
});

test("ExternalPrioritySearchTree updates are O(log_B n) amortized and space stays O(n/B)", () => {
  for (const blockSize of [4, 16, 64]) {
    const n = 1500;
    const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 4 });
    const index = new ExternalPrioritySearchTree<number>({ store });
    const random = seeded(0x34_00b0 + blockSize);
    const made: Array<[number, number]> = [];
    let before = store.blockTransfers;
    for (let i = 0; i < n; i++) {
      const point: [number, number] = [randomInt(random, 0, n / 2), randomInt(random, 0, n)];
      index.insert(point[0], point[1], i);
      made.push(point);
    }
    const insertCost = (store.blockTransfers - before) / n;
    assert.ok(insertCost <= 20 * logB(n, blockSize), `B=${blockSize}: ${insertCost.toFixed(1)} transfers per insert`);
    assert.ok(store.pageCount <= 12 * (n / blockSize) + 16, `B=${blockSize}: ${store.pageCount} blocks for ${n} points`);
    before = store.blockTransfers;
    let deleted = 0;
    for (let i = 0; i < n; i++) {
      if (i % 4 === 0) continue;
      const [x, y] = made[i] as [number, number];
      assert.equal(index.delete(x, y), true);
      deleted++;
    }
    const deleteCost = (store.blockTransfers - before) / deleted;
    assert.ok(deleteCost <= 20 * logB(n, blockSize), `B=${blockSize}: ${deleteCost.toFixed(1)} transfers per delete`);
    assert.ok(store.pageCount <= 24 * (index.size / blockSize) + 16, `B=${blockSize}: ${store.pageCount} blocks for ${index.size} points`);
    assert.equal(index.validate(), true);
  }
});

test("external interval and priority search trees match brute force for B = 1..6 (duplicates, degenerate, absent deletes)", () => {
  for (let blockSize = 1; blockSize <= 6; blockSize++) {
    const random = seeded(0x34_00c0 + blockSize);
    const store = new MemoryBlockStore({ blockSize, memorySize: 2 * blockSize });
    const intervals = new ExternalIntervalTree<unknown>({ store });
    const points = new ExternalPrioritySearchTree<unknown>({ store });
    const intervalRef: Array<{ lo: number; hi: number; value: unknown }> = [];
    const pointRef: Array<{ x: number; y: number; value: unknown }> = [];
    for (let step = 0; step < 500; step++) {
      const a = randomInt(random, 0, 12);
      const b = random() < 0.3 ? a : a + randomInt(random, 0, 8);
      const value = random() < 0.5 ? { tag: randomInt(random, 0, 2) } : randomInt(random, 0, 2);
      const roll = random();
      if (roll < 0.55) {
        intervals.insert(a, b, value);
        intervalRef.push({ lo: a, hi: b, value });
        points.insert(a, b, value);
        pointRef.push({ x: a, y: b, value });
      } else if (roll < 0.8) {
        const withValue = random() < 0.5;
        const at = intervalRef.findIndex(
          (entry) => entry.lo === a && entry.hi === b && (!withValue || JSON.stringify(entry.value) === JSON.stringify(value)),
        );
        assert.equal(intervals.delete(a, b, withValue ? value : undefined), at >= 0);
        if (at >= 0) intervalRef.splice(at, 1);
        const pointAt = pointRef.findIndex((entry) => entry.x === a && entry.y === b);
        assert.equal(points.delete(a, b), pointAt >= 0);
        if (pointAt >= 0) pointRef.splice(pointAt, 1);
      } else {
        const q = randomInt(random, -1, 21) + (random() < 0.3 ? 0.5 : 0);
        assert.deepEqual(intervals.stab(q), intervalRef.filter((entry) => entry.lo <= q && q <= entry.hi).map((entry) => entry.value));
        const xMax = a + randomInt(random, 0, 6);
        assert.deepEqual(
          points.query3Sided(a, xMax, q),
          pointRef.filter((entry) => entry.x >= a && entry.x <= xMax && entry.y <= q).map((entry) => entry.value),
        );
      }
      if (step % 100 === 99) {
        const reads = store.reads;
        const writes = store.writes;
        assert.equal(intervals.validate(), true);
        assert.equal(points.validate(), true);
        assert.equal(store.reads, reads, "validate() reads nothing through the counters");
        assert.equal(store.writes, writes);
      }
    }
    assert.equal(intervals.size, intervalRef.length);
    assert.equal(points.size, pointRef.length);
  }
});

test("ExternalPrioritySearchTree stays logarithmic at B = 2, M = 2B and frees its blocks", () => {
  const n = 1500;
  for (const descending of [false, true]) {
    const store = new MemoryBlockStore({ blockSize: 2, memorySize: 4 });
    const index = new ExternalPrioritySearchTree<number>({ store });
    for (let step = 0; step < n; step++) index.insert(descending ? n - step : step, step % 7, step);
    const before = store.reads;
    assert.equal(index.query3Sided(n / 2, n / 2, 100).length, 1);
    assert.ok(store.reads - before <= 6 * Math.log2(n), `query read ${store.reads - before} blocks`);
    assert.equal(index.validate(), true);
    for (let step = 0; step < n; step++) assert.equal(index.delete(descending ? n - step : step, step % 7), true);
    assert.equal(index.size, 0);
    assert.ok(store.pageCount <= 2, `${store.pageCount} blocks remain`);
  }
});

test("ExternalPrioritySearchTree.validate detects corrupted Y-sets and query structures without counting transfers", () => {
  const make = (): { store: MemoryBlockStore; index: ExternalPrioritySearchTree<number> } => {
    const store = new MemoryBlockStore({ blockSize: 4, memorySize: 16 });
    const index = new ExternalPrioritySearchTree<number>({ store });
    for (let value = 0; value < 200; value++) index.insert(value, (value * 11) % 17, value);
    return { store, index };
  };
  for (const [tag, change] of [
    ["PY", (image: { items: unknown[] }) => image.items.reverse()],
    ["QS", (image: { items: unknown[] }) => image.items.push([1e9, -5, 99999, 0])],
    ["PL", (image: { items: unknown[] }) => image.items.push([1e9, -5, 99999, 0])],
  ] as const) {
    const { store, index } = make();
    assert.equal(index.validate(), true);
    const [block] = blocksTagged(store, tag);
    assert.ok(block !== undefined, `a ${tag} block exists`);
    rewriteBlock(store, block as number, change);
    const reads = store.reads;
    assert.notEqual(index.validate(), true, `corrupting a ${tag} block is detected`);
    assert.equal(store.reads, reads);
  }
  const { store, index } = make();
  const [buffer] = blocksTagged(store, "AXL").concat(blocksTagged(store, "PXL"));
  rewriteBlock(store, buffer as number, (image) => image.items.reverse());
  assert.match(String(index.validate()), /order/);
});
