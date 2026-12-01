import {
  LinearQuadtree,
  Octree,
  PointQuadtree,
  PRQuadtree,
  RegionQuadtree,
} from "../src/index.ts";
import type { Bounds, Point, Quadtree } from "../src/index.ts";

interface QuadtreeFactory {
  readonly name: string;
  create(bounds: Bounds): Quadtree<number>;
}

const twoDimensionalFactories: QuadtreeFactory[] = [
  {
    name: "RegionQuadtree",
    create: (bounds) =>
      new RegionQuadtree<number>({
        dimensions: 2,
        bounds,
        maxDepth: 12,
        leafCapacity: 8,
      }),
  },
  {
    name: "PointQuadtree",
    create: (bounds) =>
      new PointQuadtree<number>({
        dimensions: 2,
        bounds,
        maxDepth: 12,
        leafCapacity: 8,
      }),
  },
  {
    name: "PRQuadtree",
    create: (bounds) =>
      new PRQuadtree<number>({
        dimensions: 2,
        bounds,
        maxDepth: 12,
        leafCapacity: 8,
      }),
  },
  {
    name: "LinearQuadtree",
    create: (bounds) =>
      new LinearQuadtree<number>({
        dimensions: 2,
        bounds,
        maxDepth: 12,
        leafCapacity: 8,
      }),
  },
];

const threeDimensionalFactories: QuadtreeFactory[] = [
  {
    name: "Octree",
    create: (bounds) =>
      new Octree<number>({
        dimensions: 3,
        bounds,
        maxDepth: 12,
        leafCapacity: 8,
      }),
  },
];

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

function randomPoint(random: () => number, dimensions: number): number[] {
  const point = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    point[axis] = random() * 1_000;
  }
  return point;
}

function linearNearest(
  points: readonly Point[],
  values: readonly number[],
  query: Point,
  k: number,
): number[] {
  const scored: Array<{ value: number; distance: number }> = [];
  for (let index = 0; index < points.length; index++) {
    const point = points[index] as Point;
    let sum = 0;
    for (let axis = 0; axis < query.length; axis++) {
      const difference = (point[axis] as number) - (query[axis] as number);
      sum += difference * difference;
    }
    scored.push({ value: values[index] as number, distance: Math.sqrt(sum) });
  }
  scored.sort((a, b) => a.distance - b.distance);
  return scored.slice(0, k).map((entry) => entry.value);
}

function linearBox(
  points: readonly Point[],
  values: readonly number[],
  bounds: Bounds,
): number[] {
  const found: number[] = [];
  for (let index = 0; index < points.length; index++) {
    const point = points[index] as Point;
    let inside = true;
    for (let axis = 0; axis < point.length; axis++) {
      if (
        (point[axis] as number) < (bounds.min[axis] as number) ||
        (point[axis] as number) > (bounds.max[axis] as number)
      ) {
        inside = false;
        break;
      }
    }
    if (inside) {
      found.push(values[index] as number);
    }
  }
  return found;
}

function runCase(
  dimensions: 2 | 3,
  count: number,
  factories: QuadtreeFactory[],
): void {
  const random = seeded(0x18_7000 + dimensions * 31 + count);
  const bounds: Bounds = {
    min: new Array<number>(dimensions).fill(0),
    max: new Array<number>(dimensions).fill(1_000),
  };
  const points: Point[] = [];
  const values: number[] = [];
  for (let index = 0; index < count; index++) {
    points.push(randomPoint(random, dimensions));
    values.push(index);
  }
  const queries = Array.from({ length: 100 }, () =>
    randomPoint(random, dimensions),
  );
  const boxes = queries.map((query) => ({
    min: query.map((coordinate) => coordinate - 50),
    max: query.map((coordinate) => coordinate + 50),
  }));

  const linearNearestStart = performance.now();
  for (const query of queries) {
    linearNearest(points, values, query, 10);
  }
  const linearNearestMs = performance.now() - linearNearestStart;

  const linearBoxStart = performance.now();
  for (const box of boxes) {
    linearBox(points, values, box);
  }
  const linearBoxMs = performance.now() - linearBoxStart;

  console.log(
    `\nPart 18 quadtrees, ${dimensions}D, n = ${count}, 100 queries per operation`,
  );
  const rows: Array<Record<string, string | number>> = [
    {
      structure: "linear scan",
      "build ms": "—",
      "nearest-10 ms": linearNearestMs.toFixed(1),
      "box ms": linearBoxMs.toFixed(1),
      depth: "—",
    },
  ];

  for (const factory of factories) {
    const tree = factory.create(bounds);
    const buildMs = milliseconds(() => {
      for (let index = 0; index < points.length; index++) {
        tree.insert(points[index] as Point, values[index] as number);
      }
    });
    const nearestMs = milliseconds(() => {
      for (const query of queries) {
        tree.nearest(query, 10);
      }
    });
    const boxMs = milliseconds(() => {
      for (const box of boxes) {
        tree.search(box);
      }
    });
    if (tree.validate() !== true) {
      throw new Error(`${factory.name} failed validation`);
    }
    rows.push({
      structure: factory.name,
      "build ms": buildMs.toFixed(1),
      "nearest-10 ms": nearestMs.toFixed(1),
      "box ms": boxMs.toFixed(1),
      depth: tree.depth,
    });
  }
  console.table(rows);
}

for (const count of [2_000, 8_000]) {
  runCase(2, count, twoDimensionalFactories);
  runCase(3, count, threeDimensionalFactories);
}
