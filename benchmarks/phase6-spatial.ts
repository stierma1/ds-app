import {
  BallTree,
  CoverTree,
  KdTree,
  MetricTree,
  RangeTreeD,
  SpatialHash,
  VantagePointTree,
} from "../src/index.ts";
import type { Point, PointIndex } from "../src/index.ts";

interface SpatialFactory {
  readonly name: string;
  create(dimensions: number): PointIndex<number>;
}

const factories: SpatialFactory[] = [
  {
    name: "KdTree",
    create: (dimensions) => new KdTree<number>({ dimensions }),
  },
  {
    name: "BallTree",
    create: (dimensions) => new BallTree<number>({ dimensions, leafSize: 8 }),
  },
  {
    name: "CoverTree",
    create: (dimensions) => new CoverTree<number>({ dimensions }),
  },
  {
    name: "RangeTreeD",
    create: (dimensions) => new RangeTreeD<number>({ dimensions }),
  },
  {
    name: "VantagePointTree",
    create: (dimensions) => new VantagePointTree<number>({ dimensions }),
  },
  {
    name: "MetricTree",
    create: (dimensions) => new MetricTree<number>({ dimensions }),
  },
  {
    name: "SpatialHash",
    create: (dimensions) =>
      new SpatialHash<number>({
        dimensions,
        cellSize: dimensions <= 2 ? 10 : dimensions === 3 ? 20 : 50,
      }),
  },
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function randomPoint(random: () => number, dimensions: number): number[] {
  const point = new Array<number>(dimensions);
  for (let index = 0; index < dimensions; index++) {
    point[index] = random() * 1_000;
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

function runCase(dimensions: number, count: number): void {
  const random = seeded(0x6a7a + dimensions * 31 + count);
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

  console.log(
    `\nSpatial indexes, ${dimensions}D, n = ${count}, 100 queries per operation`,
  );
  const rows: Array<Record<string, string | number>> = [];

  const linearStart = performance.now();
  for (const query of queries) {
    linearNearest(points, values, query, 10);
  }
  const linearNearestMs = performance.now() - linearStart;
  const linearBoxStart = performance.now();
  for (const box of boxes) {
    for (let index = 0; index < points.length; index++) {
      const point = points[index] as Point;
      let inside = true;
      for (let axis = 0; axis < dimensions; axis++) {
        if (
          (point[axis] as number) < (box.min[axis] as number) ||
          (point[axis] as number) > (box.max[axis] as number)
        ) {
          inside = false;
          break;
        }
      }
      if (!inside) {
        continue;
      }
    }
  }
  const linearBoxMs = performance.now() - linearBoxStart;
  rows.push({
    implementation: "linear scan",
    "build ms": "-",
    "nearest k=10 ms": linearNearestMs.toFixed(1),
    "box search ms": linearBoxMs.toFixed(1),
    "radius 75 ms": "-",
    "heap delta MB": "-",
  });

  for (const factory of factories) {
    const index = factory.create(dimensions);
    const before = process.memoryUsage().heapUsed;
    const buildMs = milliseconds(() => {
      index.build(
        points.map((point, value): [Point, number] => [point, value]),
      );
    });
    const after = process.memoryUsage().heapUsed;
    if (index.validate() !== true) {
      throw new Error(`${factory.name} failed validation after build`);
    }

    const nearestMs = milliseconds(() => {
      for (const query of queries) {
        index.nearest(query, 10);
      }
    });
    const searchMs = milliseconds(() => {
      for (const box of boxes) {
        index.search(box);
      }
    });
    const radiusMs = milliseconds(() => {
      for (const query of queries) {
        index.range(query, 75);
      }
    });

    const sanityQuery = queries[0] as Point;
    const expected = linearNearest(points, values, sanityQuery, 10);
    const actual = index.nearest(sanityQuery, 10).map((entry) => entry.value);
    if (expected.join(",") !== actual.join(",")) {
      throw new Error(
        `${factory.name} nearest mismatch: ${actual.join(",")} != ${expected.join(",")}`,
      );
    }
    if (index.validate() !== true) {
      throw new Error(`${factory.name} failed validation after queries`);
    }

    rows.push({
      implementation: factory.name,
      "build ms": buildMs.toFixed(1),
      "nearest k=10 ms": nearestMs.toFixed(1),
      "box search ms": searchMs.toFixed(1),
      "radius 75 ms": radiusMs.toFixed(1),
      "heap delta MB": ((after - before) / 1024 / 1024).toFixed(1),
    });
  }

  console.table(rows);
}

runCase(2, 10_000);
runCase(3, 5_000);
runCase(4, 2_000);
