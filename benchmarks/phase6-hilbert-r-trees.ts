import { HilbertRTree, RTree } from "../src/index.ts";
import type { Bounds, NearestResult } from "../src/index.ts";

interface BucketEntry {
  bounds: Bounds;
  value: number;
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function randomBounds(random: () => number, dimensions: number): Bounds {
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    min[axis] = random() * 1_000;
    max[axis] = (min[axis] as number) + random() * 25;
  }
  return { min, max };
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

function boxDistance(point: readonly number[], bounds: Bounds): number {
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

function linearSearch(
  entries: readonly BucketEntry[],
  query: Bounds,
): number[] {
  const found: number[] = [];
  for (const entry of entries) {
    if (intersects(entry.bounds, query)) {
      found.push(entry.value);
    }
  }
  return found;
}

function linearNearest(
  entries: readonly BucketEntry[],
  point: readonly number[],
  k: number,
): NearestResult<number>[] {
  return entries
    .map((entry) => ({
      value: entry.value,
      distance: boxDistance(point, entry.bounds),
    }))
    .sort(
      (a, b) =>
        a.distance - b.distance ||
        entries[a.value]!.value - entries[b.value]!.value,
    )
    .slice(0, k);
}

function runCase(dimensions: number, count: number): void {
  const random = seeded(0x20_5000 + dimensions * 31 + count);
  const entries: BucketEntry[] = [];
  for (let index = 0; index < count; index++) {
    entries.push({ bounds: randomBounds(random, dimensions), value: index });
  }
  const queryPoints = Array.from({ length: 100 }, () =>
    Array.from({ length: dimensions }, () => random() * 1_000),
  );
  const queryBoxes = queryPoints.map((point) => ({
    min: point.map((coordinate) => coordinate - 40),
    max: point.map((coordinate) => coordinate + 40),
  }));

  const linearSearchMs = milliseconds(() => {
    for (const query of queryBoxes) {
      linearSearch(entries, query);
    }
  });
  const linearNearestMs = milliseconds(() => {
    for (const point of queryPoints) {
      linearNearest(entries, point, 10);
    }
  });

  console.log(
    `\nPart 20 Hilbert R-tree, ${dimensions}D, n = ${count}, 100 queries per operation`,
  );
  const rows: Array<Record<string, string | number>> = [
    {
      structure: "linear scan",
      "insert ms": "-",
      "bulk ms": "-",
      "search ms": linearSearchMs.toFixed(1),
      "nearest-10 ms": linearNearestMs.toFixed(1),
      height: "-",
      validate: "-",
    },
  ];

  const inserted = new HilbertRTree<number>({ dimensions, maxEntries: 16 });
  const insertMs = milliseconds(() => {
    for (const entry of entries) {
      inserted.insert(entry.bounds, entry.value);
    }
  });
  const searchMs = milliseconds(() => {
    for (const query of queryBoxes) {
      inserted.search(query);
    }
  });
  const nearestMs = milliseconds(() => {
    for (const point of queryPoints) {
      inserted.nearest(point, 10);
    }
  });
  if (inserted.validate() !== true) {
    throw new Error("HilbertRTree failed validation after insertion");
  }
  rows.push({
    structure: "HilbertRTree (insert)",
    "insert ms": insertMs.toFixed(1),
    "bulk ms": "-",
    "search ms": searchMs.toFixed(1),
    "nearest-10 ms": nearestMs.toFixed(1),
    height: inserted.height,
    validate: String(inserted.validate()),
  });

  const packed = new HilbertRTree<number>({ dimensions, maxEntries: 16 });
  const bulkMs = milliseconds(() => {
    packed.bulkLoad(
      entries.map((entry): [Bounds, number] => [entry.bounds, entry.value]),
    );
  });
  const packedSearchMs = milliseconds(() => {
    for (const query of queryBoxes) {
      packed.search(query);
    }
  });
  const packedNearestMs = milliseconds(() => {
    for (const point of queryPoints) {
      packed.nearest(point, 10);
    }
  });
  if (packed.validate() !== true) {
    throw new Error("HilbertRTree failed validation after bulkLoad");
  }
  rows.push({
    structure: "HilbertRTree (bulk)",
    "insert ms": "-",
    "bulk ms": bulkMs.toFixed(1),
    "search ms": packedSearchMs.toFixed(1),
    "nearest-10 ms": packedNearestMs.toFixed(1),
    height: packed.height,
    validate: String(packed.validate()),
  });

  const baseline = new RTree<number>({
    dimensions,
    maxEntries: 16,
    split: "quadratic",
  });
  const baselineInsertMs = milliseconds(() => {
    for (const entry of entries) {
      baseline.insert(entry.bounds, entry.value);
    }
  });
  const baselineSearchMs = milliseconds(() => {
    for (const query of queryBoxes) {
      baseline.search(query);
    }
  });
  const baselineNearestMs = milliseconds(() => {
    for (const point of queryPoints) {
      baseline.nearest(point, 10);
    }
  });
  if (baseline.validate() !== true) {
    throw new Error("RTree/quadratic failed validation after insertion");
  }
  rows.push({
    structure: "RTree/quadratic (insert)",
    "insert ms": baselineInsertMs.toFixed(1),
    "bulk ms": "-",
    "search ms": baselineSearchMs.toFixed(1),
    "nearest-10 ms": baselineNearestMs.toFixed(1),
    height: baseline.height,
    validate: String(baseline.validate()),
  });

  console.table(rows);
}

for (const count of [4_000, 16_000]) {
  runCase(2, count);
  runCase(3, count);
}
