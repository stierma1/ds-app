import {
  buildCutting,
  buildCuttingPartitionTree,
  buildHierarchicalCutting,
  buildPartitionTree,
  HierarchicalCutting,
} from "../src/index.ts";
import type { Hyperplane, Point } from "../src/index.ts";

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

function randomLines(count: number, random: () => number): Hyperplane[] {
  const lines: Hyperplane[] = [];
  for (let index = 0; index < count; index++) {
    lines.push({
      normal: [random() * 2 - 1, random() * 2 - 1],
      offset: random() * 20 - 10,
    });
  }
  return lines;
}

/** Entries stored in the hierarchy's per-node hyperplane lists (the O(n²) space term). */
function storedEntries(locator: HierarchicalCutting): number {
  type Node = { positive: number[]; negative: number[]; touching: number[]; crossing: number[]; plus?: Node; minus?: Node };
  let total = 0;
  const root = (locator as unknown as { root: Node | undefined }).root;
  const stack: Node[] = root === undefined ? [] : [root];
  while (stack.length > 0) {
    const node = stack.pop() as Node;
    total += node.positive.length + node.negative.length + node.touching.length + node.crossing.length;
    if (node.plus !== undefined) {
      stack.push(node.plus);
    }
    if (node.minus !== undefined) {
      stack.push(node.minus);
    }
  }
  return total;
}

function run(): void {
  console.log("\nPart 37 cuttings");
  const random = seeded(0x37_00_37);

  const cuttingRows: Record<string, string>[] = [];
  for (const count of [50, 100, 200, 400]) {
    for (const r of [2, 4, 8, 16]) {
      const lines = randomLines(count, random);
      let cutting!: ReturnType<typeof buildCutting>;
      const buildMs = milliseconds(() => {
        cutting = buildCutting(lines, r, { dimensions: 2, rng: count + r });
      });
      const cellCount = cutting.cells.length;
      let sink = 0;
      const locateMs = milliseconds(() => {
        for (let sample = 0; sample < 2_000; sample++) {
          const point: Point = [random() * 60 - 30, random() * 60 - 30];
          try {
            sink += cutting.locate(point).crossing.length;
          } catch {
            sink += 0;
          }
        }
      });
      const validateMs = milliseconds(() => {
        if (cutting.validate() !== true) {
          throw new Error("cutting failed validation");
        }
      });
      cuttingRows.push({
        lines: String(count),
        r: String(r),
        cells: String(cellCount),
        "build ms": buildMs.toFixed(2),
        "2000 locates ms": locateMs.toFixed(2),
        "validate ms": validateMs.toFixed(2),
        sink: String(sink),
      });
    }
  }
  console.table(cuttingRows);

  const arrangementRows: Record<string, string>[] = [];
  for (const count of [20, 40, 80, 160, 320, 640]) {
    const lines = randomLines(count, random);
    let locator!: HierarchicalCutting;
    const buildMs = milliseconds(() => {
      locator = buildHierarchicalCutting(lines, { dimensions: 2, rng: count });
    });
    let sink = 0;
    const queryMs = milliseconds(() => {
      for (let sample = 0; sample < 5_000; sample++) {
        const point: Point = [random() * 60 - 30, random() * 60 - 30];
        sink += locator.locate(point).above.length;
      }
    });
    const validateMs = milliseconds(() => {
      if (locator.validate() !== true) {
        throw new Error("arrangement failed validation");
      }
    });
    arrangementRows.push({
      lines: String(count),
      levels: String(locator.levels),
      "stored / n²": (storedEntries(locator) / (count * count)).toFixed(2),
      "build ms": buildMs.toFixed(2),
      "5000 locates ms": queryMs.toFixed(2),
      "validate ms": validateMs.toFixed(2),
      sink: String(sink),
    });
  }
  console.table(arrangementRows);

  const treeRows: Record<string, string>[] = [];
  for (const count of [1_000, 10_000, 100_000]) {
    const points: Point[] = [];
    for (let index = 0; index < count; index++) {
      points.push([random() * 2_000 - 1_000, random() * 2_000 - 1_000]);
    }
    let tree!: ReturnType<typeof buildPartitionTree>;
    const buildMs = milliseconds(() => {
      tree = buildPartitionTree(points, { dimensions: 2, leafSize: 10 });
    });
    const queries: Point[][] = [];
    for (let sample = 0; sample < 500; sample++) {
      const x = random() * 2_000 - 1_000;
      const y = random() * 2_000 - 1_000;
      const size = 10 + random() * 100;
      queries.push([
        [x - size, y - size],
        [x + size, y - size],
        [x, y + size],
      ]);
    }
    let sink = 0;
    const queryMs = milliseconds(() => {
      for (const simplex of queries) {
        sink += tree.query(simplex).length;
      }
    });
    const countMs = milliseconds(() => {
      for (const simplex of queries) {
        sink += tree.count(simplex);
      }
    });
    // Large triangles whose boundary crosses the whole set: O(sqrt n) nodes, not O(n).
    const spanningMs = milliseconds(() => {
      for (let sample = 0; sample < 500; sample++) {
        sink += tree.count([
          [random() * 4_000 - 3_000, -1_500],
          [random() * 4_000 - 1_000, -1_500],
          [random() * 2_000 - 1_000, 3_000],
        ]);
      }
    });
    const validateMs = milliseconds(() => {
      if (tree.validate() !== true) {
        throw new Error("partition tree failed validation");
      }
    });
    treeRows.push({
      points: String(count),
      "build ms": buildMs.toFixed(2),
      "500 queries ms": queryMs.toFixed(2),
      "500 counts ms": countMs.toFixed(2),
      "500 spanning counts ms": spanningMs.toFixed(2),
      "validate ms": validateMs.toFixed(2),
      sink: String(sink),
    });
  }
  console.table(treeRows);

  // Deterministic (Chazelle-style) cuttings: cells / r^d and counted sign tests / (n r^{d-1}).
  const deterministicRows: Record<string, string>[] = [];
  for (const count of [400, 1_600]) {
    const lines = randomLines(count, random);
    for (const r of [4, 8, 16, 32]) {
      let cutting!: ReturnType<typeof buildCutting> & { statistics: { signTests: number; levels: number } };
      const buildMs = milliseconds(() => {
        cutting = buildCutting(lines, r, { dimensions: 2, method: "deterministic" }) as typeof cutting;
      });
      const randomCells = buildCutting(lines, r, { dimensions: 2 }).cells.length;
      deterministicRows.push({
        d: "2",
        n: String(count),
        r: String(r),
        cells: String(cutting.cells.length),
        "cells / r^d": (cutting.cells.length / r ** 2).toFixed(2),
        "random cells / r^d": (randomCells / r ** 2).toFixed(2),
        "sign tests / (n r^{d-1})": (cutting.statistics.signTests / (count * r)).toFixed(1),
        levels: String(cutting.statistics.levels),
        "build ms": buildMs.toFixed(2),
      });
    }
  }
  const planes: Hyperplane[] = [];
  for (let index = 0; index < 120; index++) {
    planes.push({ normal: [random() - 0.5, random() - 0.5, random() - 0.5], offset: (random() - 0.5) * 4 });
  }
  for (const r of [2, 4, 6]) {
    let cutting!: ReturnType<typeof buildCutting> & { statistics: { signTests: number; levels: number } };
    const buildMs = milliseconds(() => {
      cutting = buildCutting(planes, r, { dimensions: 3, method: "deterministic" }) as typeof cutting;
    });
    const randomCells = buildCutting(planes, r, { dimensions: 3 }).cells.length;
    deterministicRows.push({
      d: "3",
      n: String(planes.length),
      r: String(r),
      cells: String(cutting.cells.length),
      "cells / r^d": (cutting.cells.length / r ** 3).toFixed(1),
      "random cells / r^d": (randomCells / r ** 3).toFixed(1),
      "sign tests / (n r^{d-1})": (cutting.statistics.signTests / (planes.length * r * r)).toFixed(0),
      levels: String(cutting.statistics.levels),
      "build ms": buildMs.toFixed(2),
    });
  }
  console.table(deterministicRows);

  // Multilevel cutting tree: polylog query work, n^d polylog n space.
  const cuttingTreeRows: Record<string, string>[] = [];
  for (const [dimensions, count] of [[2, 32], [2, 64], [2, 128], [3, 24], [3, 48]] as const) {
    const points: Point[] = [];
    for (let index = 0; index < count; index++) {
      points.push(Array.from({ length: dimensions }, () => random() * 2 - 1));
    }
    let tree!: ReturnType<typeof buildCuttingPartitionTree>;
    const buildMs = milliseconds(() => {
      tree = buildCuttingPartitionTree(points, { dimensions });
    });
    const kd = buildPartitionTree(points, { dimensions });
    const queries: Point[][] = [];
    for (let sample = 0; sample < 500; sample++) {
      queries.push(
        dimensions === 2
          ? [[random() * 4 - 3, -1.5], [random() * 4 - 1, -1.5], [random() * 2 - 1, 3]]
          : [[-3, -3, -3], [random() * 6, -3, -3], [-3, random() * 6, -3], [-3, -3, random() * 6]],
      );
    }
    let work = 0;
    let sink = 0;
    const queryMs = milliseconds(() => {
      for (const simplex of queries) {
        sink += tree.count(simplex);
        work += tree.lastQueryStatistics.nodes + tree.lastQueryStatistics.pointTests;
      }
    });
    const kdMs = milliseconds(() => {
      for (const simplex of queries) {
        sink -= kd.count(simplex);
      }
    });
    const storage = tree.storage();
    const log = Math.log2(count);
    cuttingTreeRows.push({
      d: String(dimensions),
      n: String(count),
      "build ms": buildMs.toFixed(1),
      "stored indices": String(storage.storedIndices),
      "stored / (n^d log^{d} n)": (storage.storedIndices / (count ** dimensions * log ** dimensions)).toFixed(3),
      "query work / log^{d+1} n": (work / queries.length / log ** (dimensions + 1)).toFixed(3),
      "500 counts ms": queryMs.toFixed(2),
      "kd 500 counts ms": kdMs.toFixed(2),
      "sink (0)": String(sink),
    });
  }
  console.table(cuttingTreeRows);
}

run();
