import {
  buildCutting,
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
  for (const count of [20, 40, 80, 160]) {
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
      "validate ms": validateMs.toFixed(2),
      sink: String(sink),
    });
  }
  console.table(treeRows);
}

run();
