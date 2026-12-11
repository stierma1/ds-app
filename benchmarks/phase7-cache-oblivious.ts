import {
  CacheObliviousBTree,
  FunnelHeap,
  PackedMemoryArray,
  SimulatedBlockModel,
  VebLayoutTree,
  funnelSort,
} from "../src/index.ts";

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

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function run(): void {
  const random = seeded(0x30_0007);
  console.log("\nPart 30 cache-oblivious structures");

  const count = 100_000;
  const keys: number[] = [];
  const keySet = new Set<number>();
  while (keys.length < count) {
    const key = randomInt(random, 0, 10_000_000);
    if (!keySet.has(key)) {
      keySet.add(key);
      keys.push(key);
    }
  }
  const sortedPairs: Array<[number, number]> = [...keys]
    .sort((a, b) => a - b)
    .map((key, index) => [key, index]);
  const probes = Array.from({ length: 100_000 }, () =>
    randomInt(random, 0, 10_000_000));
  let sink = 0;

  let staticTree!: VebLayoutTree<number, number>;
  const staticBuildMs = milliseconds(() => {
    staticTree = VebLayoutTree.fromSortedEntries(sortedPairs);
  });
  const staticGetMs = milliseconds(() => {
    for (const probe of probes) {
      sink += staticTree.get(probe) === undefined ? 0 : 1;
    }
  });
  const staticRangeMs = milliseconds(() => {
    for (let index = 0; index < 1000; index++) {
      const lo = randomInt(random, 0, 10_000_000);
      const hi = lo + 50_000;
      for (const entry of staticTree.range(lo, hi)) {
        sink += entry[0] === undefined ? 0 : 1;
      }
    }
  });
  const staticValidateMs = milliseconds(() => {
    if (staticTree.validate() !== true) {
      throw new Error("VebLayoutTree failed validation");
    }
  });
  console.log(`\nVebLayoutTree n=${count}, 100k get probes, 1k ranges`);
  console.table([
    {
      "build ms": staticBuildMs.toFixed(1),
      "get ms": staticGetMs.toFixed(1),
      "range ms": staticRangeMs.toFixed(1),
      "validate ms": staticValidateMs.toFixed(1),
    },
  ]);

  console.log("\nSimulated transfers for the same 100k searches");
  const transferRows: Array<Record<string, string>> = [];
  for (const blockSize of [16, 64, 256, 1024]) {
    const model = new SimulatedBlockModel({
      blockSize,
      cacheSize: blockSize * 8,
    });
    const tree = VebLayoutTree.fromSortedEntries(sortedPairs, {
      blockModel: model,
    });
    model.reset();
    for (const probe of probes) {
      tree.get(probe);
    }
    transferRows.push({
      "block size B": String(blockSize),
      transfers: String(tree.transfers),
      "transfers / probe": (tree.transfers / probes.length).toFixed(2),
    });
  }
  console.table(transferRows);

  let pma!: PackedMemoryArray<number>;
  const pmaInsertMs = milliseconds(() => {
    pma = new PackedMemoryArray<number>((a, b) => a - b);
    for (const key of keys) {
      pma.insert(key);
    }
  });
  const pmaScanMs = milliseconds(() => {
    for (let index = 0; index < 1000; index++) {
      const lo = randomInt(random, 0, 10_000_000);
      const hi = lo + 50_000;
      for (const value of pma.scan(lo, hi)) {
        sink += value === undefined ? 0 : 1;
      }
    }
  });
  const pmaDeleteMs = milliseconds(() => {
    for (let index = 0; index < keys.length; index += 2) {
      sink += pma.delete(keys[index] as number) ? 1 : 0;
    }
  });
  const pmaValidateMs = milliseconds(() => {
    if (pma.validate() !== true) {
      throw new Error("PackedMemoryArray failed validation");
    }
  });
  console.log(`\nPackedMemoryArray n=${count}, 1k scan windows`);
  console.table([
    {
      "insert ms": pmaInsertMs.toFixed(1),
      "scan ms": pmaScanMs.toFixed(1),
      "delete half ms": pmaDeleteMs.toFixed(1),
      "validate ms": pmaValidateMs.toFixed(1),
      capacity: String(pma.capacity),
    },
  ]);

  const btreeModel = new SimulatedBlockModel({
    blockSize: 64,
    cacheSize: 512,
  });
  let btree!: CacheObliviousBTree<number, number>;
  const btreeBuildMs = milliseconds(() => {
    btree = new CacheObliviousBTree<number, number>((a, b) => a - b, {
      blockModel: btreeModel,
    });
    for (const key of keys) {
      btree.set(key, key);
    }
  });
  btreeModel.reset();
  const btreeGetMs = milliseconds(() => {
    for (const probe of probes) {
      sink += btree.get(probe) === undefined ? 0 : 1;
    }
  });
  const btreePredMs = milliseconds(() => {
    for (const probe of probes) {
      sink += btree.predecessor(probe)?.[0] ?? 0;
    }
  });
  const btreeValidateMs = milliseconds(() => {
    if (btree.validate() !== true) {
      throw new Error("CacheObliviousBTree failed validation");
    }
  });
  const btreeDeleteMs = milliseconds(() => {
    for (let index = 0; index < keys.length; index += 2) {
      sink += btree.delete(keys[index] as number) ? 1 : 0;
    }
  });
  console.log(`\nCacheObliviousBTree n=${count}, B=64, 100k get/pred probes, sink=${sink % 7}`);
  console.table([
    {
      "build ms": btreeBuildMs.toFixed(1),
      "get ms": btreeGetMs.toFixed(1),
      "pred ms": btreePredMs.toFixed(1),
      "delete half ms": btreeDeleteMs.toFixed(1),
      "validate ms": btreeValidateMs.toFixed(1),
      "index transfers": String(btree.transfers),
    },
  ]);

  const heapCount = 200_000;
  let heap!: FunnelHeap<number>;
  const heapPushMs = milliseconds(() => {
    heap = new FunnelHeap<number>((a, b) => a - b);
    for (let index = 0; index < heapCount; index++) {
      heap.push(randomInt(random, 0, 10_000_000));
    }
  });
  const heapPopMs = milliseconds(() => {
    while (heap.pop() !== undefined) {
      sink++;
    }
  });
  console.log(`\nFunnelHeap ${heapCount} pushes`);
  console.table([
    {
      "push ms": heapPushMs.toFixed(1),
      "pop all ms": heapPopMs.toFixed(1),
    },
  ]);

  const sortInput = Array.from({ length: count }, () =>
    randomInt(random, -1_000_000, 1_000_000));
  let sorted!: number[];
  const funnelSortMs = milliseconds(() => {
    sorted = funnelSort(sortInput, (a, b) => a - b);
  });
  const nativeSortMs = milliseconds(() => {
    [...sortInput].sort((a, b) => a - b);
  });
  for (let index = 1; index < sorted.length; index++) {
    if ((sorted[index - 1] as number) > (sorted[index] as number)) {
      throw new Error("funnelSort produced an unsorted array");
    }
  }
  console.log(`\nfunnelSort n=${count}, sink=${sink % 7}`);
  console.table([
    {
      "funnelSort ms": funnelSortMs.toFixed(1),
      "native sort ms": nativeSortMs.toFixed(1),
    },
  ]);
}

run();
