import {
  BufferTree,
  ExternalIntervalTree,
  ExternalMemoryBlockStore as MemoryBlockStore,
  ExternalPriorityQueue,
  ExternalPrioritySearchTree,
  externalSort,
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

/** Transfers divided by the sorting bound (n / B) log_{M/B}(n / B); flat across rows means the bound holds. */
function sortRatio(transfers: number, n: number, blockSize: number, memorySize: number): string {
  const bound = (n / blockSize) * Math.max(1, Math.log(n / blockSize) / Math.log(memorySize / blockSize));
  return (transfers / bound).toFixed(2);
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

async function run(): Promise<void> {
  const random = seeded(0x34_0007);
  let sink = 0;
  console.log("\nPart 34 external-memory structures");

  const bufferCount = 20_000;
  const bufferKeys = Array.from({ length: bufferCount }, () =>
    randomInt(random, 0, 1_000_000));
  const bufferBottom: Record<string, string>[] = [];
  for (const blockSize of [8, 32, 128]) {
    const store = new MemoryBlockStore({
      blockSize,
      memorySize: blockSize * 8,
    });
    const tree = new BufferTree<number, number>((a, b) => a - b, { store });
    const insertMs = milliseconds(() => {
      for (let index = 0; index < bufferKeys.length; index++) {
        tree.insert(bufferKeys[index] as number, index);
      }
      tree.flush();
    });
    const insertTransfers = store.blockTransfers;
    const queryMs = milliseconds(() => {
      for (let index = 0; index < 5000; index++) {
        sink += tree.minimum()?.[1] === undefined ? 0 : 1;
      }
    });
    const rangeMs = await (async (): Promise<number> => {
      const start = performance.now();
      for (let index = 0; index < 300; index++) {
        const lo = randomInt(random, 0, 1_000_000);
        for (const entry of await tree.rangeQuery(lo, lo + 20_000)) {
          sink += entry[0];
        }
      }
      return performance.now() - start;
    })();
    const validateMs = milliseconds(() => {
      if (tree.validate() !== true) {
        throw new Error("BufferTree failed validation");
      }
    });
    bufferBottom.push({
      B: String(blockSize),
      M: String(blockSize * 8),
      "insert ms": insertMs.toFixed(1),
      "minimum ms": queryMs.toFixed(1),
      "range ms": rangeMs.toFixed(1),
      "validate ms": validateMs.toFixed(1),
      reads: String(store.reads),
      writes: String(store.writes),
      "xfer/sort bound (insert+flush)": sortRatio(insertTransfers, bufferCount, blockSize, blockSize * 8),
    });
  }
  console.log(`\nBufferTree n=${bufferCount}, 5k minima, 300 ranges`);
  console.table(bufferBottom);

  {
    const store = new MemoryBlockStore({ blockSize: 64, memorySize: 4096 });
    const queue = new ExternalPriorityQueue<number>((a, b) => a - b, { store });
    const pushMs = milliseconds(() => {
      for (let index = 0; index < 50_000; index++) {
        queue.push(randomInt(random, 0, 1_000_000));
      }
    });
    const popMs = milliseconds(() => {
      while (queue.size > 0) {
        sink += queue.pop() as number;
      }
    });
    console.log("\nExternalPriorityQueue n=50k");
    console.table([
      {
        "push ms": pushMs.toFixed(1),
        "pop ms": popMs.toFixed(1),
        reads: String(store.reads),
        writes: String(store.writes),
        valid: String(queue.validate()),
      },
    ]);
  }

  {
    const store = new MemoryBlockStore({ blockSize: 64, memorySize: 4096 });
    const index = new ExternalIntervalTree<number>({ store });
    const intervals = Array.from({ length: 20_000 }, () => {
      const lo = randomInt(random, 0, 1_000_000);
      return [lo, lo + randomInt(random, 0, 50_000), randomInt(random, 0, 1_000_000)] as const;
    });
    const insertMs = milliseconds(() => {
      for (const [lo, hi, value] of intervals) {
        index.insert(lo, hi, value);
      }
    });
    const stabMs = milliseconds(() => {
      for (let probe = 0; probe < 3000; probe++) {
        sink += index.stab(randomInt(random, 0, 1_050_000)).length;
      }
    });
    console.log("\nExternalIntervalTree n=20k, 3k stabs");
    console.table([
      {
        "insert ms": insertMs.toFixed(1),
        "stab ms": stabMs.toFixed(1),
        reads: String(store.reads),
        writes: String(store.writes),
        valid: String(index.validate()),
      },
    ]);

    const pointStore = new MemoryBlockStore({
      blockSize: 64,
      memorySize: 4096,
    });
    const points = new ExternalPrioritySearchTree<number>({ store: pointStore });
    const pointsInsertMs = milliseconds(() => {
      for (let index = 0; index < 20_000; index++) {
        points.insert(
          randomInt(random, 0, 1_000_000),
          randomInt(random, 0, 1_000_000),
          index,
        );
      }
    });
    const queryMs = milliseconds(() => {
      for (let probe = 0; probe < 3000; probe++) {
        const xMin = randomInt(random, 0, 900_000);
        sink += points.query3Sided(
          xMin,
          xMin + 50_000,
          randomInt(random, 0, 1_000_000),
        ).length;
      }
    });
    console.log("\nExternalPrioritySearchTree n=20k, 3k three-sided queries");
    console.table([
      {
        "insert ms": pointsInsertMs.toFixed(1),
        "query ms": queryMs.toFixed(1),
        reads: String(pointStore.reads),
        writes: String(pointStore.writes),
        valid: String(points.validate()),
      },
    ]);
  }

  {
    // Worst-case layouts for a blocked B-tree: one result per leaf. Arge–Vitter
    // and Arge–Samoladas–Vitter read O(log_B n + k/B) blocks regardless.
    const rows: Record<string, string>[] = [];
    for (const blockSize of [16, 64]) {
      for (const n of [20_000, 80_000]) {
        const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 16 });
        const scattered = new ExternalIntervalTree<number>({ store });
        let before = store.blockTransfers;
        for (let i = 0; i < n; i++) scattered.insert(i, i % blockSize === 0 ? 1e9 : i + 0.5, i);
        const insertCost = (store.blockTransfers - before) / n;
        const intervalBlocks = store.pageCount;
        before = store.reads;
        const k = scattered.stab(n + 1).length;
        const stabReads = store.reads - before;
        const pointStore = new MemoryBlockStore({ blockSize, memorySize: blockSize * 16 });
        const points = new ExternalPrioritySearchTree<number>({ store: pointStore });
        before = pointStore.blockTransfers;
        for (let i = 0; i < n; i++) points.insert(i, i % blockSize === 0 ? 0 : 10, i);
        const pointInsertCost = (pointStore.blockTransfers - before) / n;
        before = pointStore.reads;
        const kp = points.query3Sided(0, n, 5).length;
        const queryReads = pointStore.reads - before;
        const bound = Math.log(n) / Math.log(blockSize) + k / blockSize;
        rows.push({
          B: String(blockSize),
          n: String(n),
          k: String(k),
          "log_B n + k/B": bound.toFixed(1),
          "stab reads": String(stabReads),
          "3-sided reads": `${queryReads} (k=${kp})`,
          "IT xfers/insert": insertCost.toFixed(1),
          "PST xfers/insert": pointInsertCost.toFixed(1),
          "IT blocks/(n/B)": (intervalBlocks / (n / blockSize)).toFixed(1),
          "PST blocks/(n/B)": (pointStore.pageCount / (n / blockSize)).toFixed(1),
        });
      }
    }
    console.log("\nScattered results (one per leaf): reads vs log_B n + k/B");
    console.table(rows);
  }

  {
    const sortCount = 100_000;
    const input = Array.from({ length: sortCount }, () =>
      randomInt(random, -1_000_000, 1_000_000));
    const sortBottom: Record<string, string>[] = [];
    for (const blockSize of [16, 64, 256]) {
      const store = new MemoryBlockStore({
        blockSize,
        memorySize: blockSize * 8,
      });
      let sorted: number[] = [];
      const sortMs = milliseconds(() => {
        sorted = externalSort(input, (a, b) => a - b, { store });
      });
      const ordered = sorted.every(
        (value, index) => index === 0 || (sorted[index - 1] as number) <= value,
      );
      sortBottom.push({
        B: String(blockSize),
        M: String(blockSize * 8),
        "sort ms": sortMs.toFixed(1),
        reads: String(store.reads),
        writes: String(store.writes),
        "xfer/sort bound": sortRatio(store.blockTransfers, sortCount, blockSize, blockSize * 8),
        ordered: String(ordered),
      });
    }
    console.log(`\nexternalSort n=${sortCount}`);
    console.table(sortBottom);
  }

  console.log(`\nsink=${sink}`);
}

await run();
