import { BSPTree } from "../src/index.ts";
import type { Point, Polygon, SplitterStrategy } from "../src/index.ts";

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

function cross(a: Point, b: Point): number[] {
  return [
    (a[1] as number) * (b[2] as number) -
      (a[2] as number) * (b[1] as number),
    (a[2] as number) * (b[0] as number) -
      (a[0] as number) * (b[2] as number),
    (a[0] as number) * (b[1] as number) -
      (a[1] as number) * (b[0] as number),
  ];
}

function cross3(a: Point, b: Point, c: Point): number[] {
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  return cross(u, v);
}

function dot(a: Point, b: Point): number {
  return (a[0] as number) * (b[0] as number) +
    (a[1] as number) * (b[1] as number) +
    (a[2] as number) * (b[2] as number);
}

function normalized(vector: Point): number[] {
  const length = Math.hypot(...vector);
  return vector.map((coordinate) => coordinate / length);
}

function makePolygon(vertices: number[][], normal: number[]): Polygon {
  const direction = normalized(normal);
  const winding = cross3(
    vertices[0] as Point,
    vertices[1] as Point,
    vertices[2] as Point,
  );
  const ordered =
    dot(winding, direction) < 0 ? [...vertices].reverse() : vertices;
  return {
    vertices: ordered,
    plane: {
      normal: direction,
      offset: -dot(direction, ordered[0] as Point),
    },
  };
}

function quad(center: Point, normal: Point, size: number): Polygon {
  const direction = normalized(normal);
  const helper = Math.abs(direction[0] as number) < 0.9
    ? ([1, 0, 0] as Point)
    : ([0, 1, 0] as Point);
  const u = normalized(cross(direction, helper));
  const v = normalized(cross(direction, u));
  const vertices: number[][] = [];
  for (const [su, sv] of [
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1],
  ] as const) {
    vertices.push(
      center.map(
        (coordinate, axis) =>
          coordinate +
          size * (su * (u[axis] as number) + sv * (v[axis] as number)),
      ),
    );
  }
  return makePolygon(vertices, direction);
}

function cube(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
): Array<[Polygon, string]> {
  const faces: Array<[number[], number[][]]> = [
    [[-1, 0, 0], [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]]],
    [[1, 0, 0], [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]],
    [[0, -1, 0], [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]],
    [[0, 1, 0], [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]]],
    [[0, 0, -1], [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]],
    [[0, 0, 1], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]],
  ];
  return faces.map(([normal, vertices], index) => [
    makePolygon(vertices, normal),
    `face-${index}`,
  ]);
}

function runSplitter(
  strategy: SplitterStrategy,
  entries: Array<[Polygon, number]>,
  viewers: Point[],
): void {
  const tree = new BSPTree<number>({ splitter: strategy, rng: 7 });
  const before = process.memoryUsage().heapUsed;
  const buildMs = milliseconds(() => tree.build(entries));
  const after = process.memoryUsage().heapUsed;
  if (tree.validate() !== true) {
    throw new Error(`${strategy} failed validation`);
  }
  const traverseMs = milliseconds(() => {
    for (const viewer of viewers) {
      tree.traverse(viewer, "back-to-front");
    }
  });
  const classifyMs = milliseconds(() => {
    for (const viewer of viewers) {
      tree.classify(viewer);
    }
  });
  console.log(
    `${strategy.padEnd(8)} build ${buildMs.toFixed(1).padStart(8)} ms` +
      `  traverse ${traverseMs.toFixed(1).padStart(8)} ms` +
      `  classify ${classifyMs.toFixed(1).padStart(7)} ms` +
      `  height ${String(tree.height).padStart(5)}` +
      `  splits ${String(tree.splitCount).padStart(7)}` +
      `  heap ${((after - before) / 1024 / 1024).toFixed(1).padStart(6)} MB`,
  );
}

function run(count: number): void {
  const random = seeded(0x6b_5d + count);
  const entries: Array<[Polygon, number]> = [];
  for (let index = 0; index < count; index++) {
    const center: Point = [
      random() * 1_000,
      random() * 1_000,
      random() * 1_000,
    ];
    const normal = normalized([
      random() * 2 - 1,
      random() * 2 - 1,
      random() * 2 - 1,
    ]);
    entries.push([quad(center, normal, 10 + random() * 40), index]);
  }

  const viewers: Point[] = Array.from({ length: 500 }, () => [
    random() * 1_000,
    random() * 1_000,
    random() * 1_000,
  ]);

  console.log(`\nBSP build and traversal, n = ${count}, 500 viewers`);
  for (const strategy of [
    "first",
    "random",
    "best",
    "longest",
  ] as SplitterStrategy[]) {
    runSplitter(strategy, entries, viewers);
  }

  const left = new BSPTree<string>();
  left.build(cube(0, 0, 0, 1, 1, 1));
  const right = new BSPTree<string>();
  right.build(cube(0.5, 0.5, 0.5, 1.5, 1.5, 1.5));
  const csgMs = milliseconds(() => {
    const result = left.union(right).intersect(right).difference(left);
    if (result.validate() !== true) {
      throw new Error("CSG result failed validation");
    }
  });
  console.log(`\nCSG chain (union, intersect, difference) ${csgMs.toFixed(1)} ms`);
}

/** Parallel triangles on the planes x = i, as [polygon, value] pairs. */
function slab(index: number): Polygon {
  return makePolygon(
    [
      [index, 0, 0],
      [index, 1, 0],
      [index, 0, 1],
    ],
    [1, 0, 0],
  );
}

/** Median-first order (height ~log2 n) or sorted order (a chain of height n). */
function slabTree(count: number, balanced: boolean): BSPTree<number> {
  const order: Array<[Polygon, number]> = [];
  if (balanced) {
    const ranges: Array<[number, number]> = [[0, count - 1]];
    while (ranges.length > 0) {
      const [lo, hi] = ranges.pop() as [number, number];
      if (lo > hi) {
        continue;
      }
      const mid = (lo + hi) >> 1;
      order.push([slab(mid), mid]);
      ranges.push([mid + 1, hi], [lo, mid - 1]);
    }
  } else {
    for (let index = 0; index < count; index++) {
      order.push([slab(index), index]);
    }
  }
  const tree = new BSPTree<number>({ splitter: "first" });
  tree.build(order);
  return tree;
}

/** Per-operation query, delete, and clip timings on balanced and degenerate trees. */
function runPointOperations(count: number): void {
  const probe = slab(0.5);
  const spanning = makePolygon(
    [
      [-1, 0.25, 0.25],
      [count + 1, 0.25, 0.25],
      [count + 1, 0.5, 0.25],
    ],
    [0, 0, 1],
  );
  // Building a chain is the O(n²) worst case, so the degenerate tree stops at 16,000 slabs.
  for (const balanced of count <= 16_000 ? [true, false] : [true]) {
    const tree = slabTree(count, balanced);
    const queries = 2_000;
    const queryMs = milliseconds(() => {
      for (let index = 0; index < queries; index++) {
        tree.query([((index * 7919) % count) + 0.5, 0.2, 0.2]);
      }
    });
    const clips = 200;
    const clipMs = milliseconds(() => {
      for (let index = 0; index < clips; index++) {
        tree.clip(probe);
      }
    });
    const spanningMs = milliseconds(() => {
      tree.clip(spanning);
    });
    const deletes = Math.min(500, count);
    const deleteMs = milliseconds(() => {
      for (let index = 0; index < deletes; index++) {
        tree.delete((index * 7919) % count);
      }
    });
    if (tree.validate() !== true) {
      throw new Error("tree failed validation after deletes");
    }
    console.log(
      `${(balanced ? "balanced" : "chain").padEnd(8)} n ${String(count).padStart(6)}` +
        `  query ${((queryMs / queries) * 1_000).toFixed(2).padStart(7)} us` +
        `  delete ${((deleteMs / deletes) * 1_000).toFixed(2).padStart(7)} us` +
        `  clip(one cell) ${((clipMs / clips) * 1_000).toFixed(2).padStart(7)} us` +
        `  clip(spanning all) ${spanningMs.toFixed(1).padStart(7)} ms`,
    );
  }
}

run(1_000);
run(5_000);

console.log("\nquery / delete / clip on parallel slabs (balanced and degenerate)");
for (const count of [4_000, 16_000, 64_000]) {
  runPointOperations(count);
}
