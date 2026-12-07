import {
  AnnulusIndex,
  ApproximateKdTree,
  BBDTree,
  euclideanDistance,
} from "../src/index.ts";
import type { ApproximateSpatialIndex, Bounds, Point } from "../src/index.ts";

interface ApproxFactory {
  readonly name: string;
  create(dimensions: number, epsilon: number): ApproximateSpatialIndex<number>;
}

const factories: ApproxFactory[] = [
  {
    name: "BBDTree",
    create: (dimensions, epsilon) =>
      new BBDTree<number>({ dimensions, epsilon }),
  },
  {
    name: "ApproximateKdTree",
    create: (dimensions, epsilon) =>
      new ApproximateKdTree<number>({ dimensions, epsilon }),
  },
  {
    name: "AnnulusIndex",
    create: (dimensions, epsilon) =>
      new AnnulusIndex<number>({ dimensions, epsilon }),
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
  query: Point,
  k: number,
): Array<{ value: number; distance: number; index: number }> {
  return points
    .map((point, index) => ({
      value: index,
      distance: euclideanDistance(query, point),
      index,
    }))
    .sort((a, b) => a.distance - b.distance || a.index - b.index)
    .slice(0, k);
}

function linearSearch(
  points: readonly Point[],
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
      found.push(index);
    }
  }
  return found;
}

function linearAnnulus(
  points: readonly Point[],
  center: Point,
  inner: number,
  outer: number,
): number[] {
  const found: number[] = [];
  for (let index = 0; index < points.length; index++) {
    const distance = euclideanDistance(center, points[index] as Point);
    if (distance >= inner && distance <= outer) {
      found.push(index);
    }
  }
  return found;
}

function runCase(dimensions: number, count: number): void {
  const random = seeded(0xa9900 + dimensions * 97 + count);
  const points: Point[] = [];
  for (let index = 0; index < count; index++) {
    points.push(randomPoint(random, dimensions));
  }
  const queries = Array.from({ length: 100 }, () =>
    randomPoint(random, dimensions),
  );
  const boxes: Bounds[] = queries.map((query) => ({
    min: query.map((coordinate) => coordinate - 80) as unknown as Point,
    max: query.map((coordinate) => coordinate + 80) as unknown as Point,
  }));
  const annulusInner = 50;
  const annulusOuter = 150;

  console.log(
    `\nApproximate indexes, ${dimensions}D, n = ${count}, 100 queries per operation`,
  );
  const rows: Array<Record<string, string | number>> = [];

  const linearNearestMs = milliseconds(() => {
    for (const query of queries) {
      linearNearest(points, query, 10);
    }
  });
  const linearSearchMs = milliseconds(() => {
    for (const box of boxes) {
      linearSearch(points, box);
    }
  });
  const linearAnnulusMs = milliseconds(() => {
    for (const query of queries) {
      linearAnnulus(points, query, annulusInner, annulusOuter);
    }
  });
  rows.push({
    implementation: "linear scan",
    epsilon: "-",
    "build ms": "-",
    "nearest k=10 ms": linearNearestMs.toFixed(1),
    "box search ms": linearSearchMs.toFixed(1),
    "annulus ms": linearAnnulusMs.toFixed(1),
  });

  for (const factory of factories) {
    for (const epsilon of [0, 0.1, 0.5]) {
      const index = factory.create(dimensions, epsilon);
      const buildMs = milliseconds(() => {
        index.build(
          points.map((point, value): [Point, number] => [point, value]),
        );
      });
      if (index.validate() !== true) {
        throw new Error(`${factory.name} failed validation after build`);
      }

      const nearestMs = milliseconds(() => {
        for (const query of queries) {
          index.nearestK(query, 10);
        }
      });
      const searchMs = milliseconds(() => {
        for (const box of boxes) {
          index.search(box);
        }
      });
      const annulusMs = milliseconds(() => {
        for (const query of queries) {
          index.annulus(query, annulusInner, annulusOuter);
        }
      });

      for (let position = 0; position < queries.length; position += 10) {
        const query = queries[position] as Point;
        const expected = linearNearest(points, query, 10);
        const actual = index.nearestK(query, 10);
        const exactDistance = (expected[0] as { distance: number }).distance;
        const actualDistance = actual[0]?.distance ?? Number.POSITIVE_INFINITY;
        if (actualDistance > (1 + epsilon) * exactDistance + 1e-9) {
          throw new Error(
            `${factory.name} epsilon ${epsilon} ratio ${actualDistance / exactDistance} exceeds ${1 + epsilon}`,
          );
        }
        if (epsilon === 0) {
          const actualValues = actual.map((entry) => entry.value).join(",");
          const expectedValues = expected.map((entry) => entry.value).join(",");
          if (actualValues !== expectedValues) {
            throw new Error(
              `${factory.name} exact nearest mismatch: ${actualValues} != ${expectedValues}`,
            );
          }
        }
      }
      if (index.validate() !== true) {
        throw new Error(`${factory.name} failed validation after queries`);
      }

      rows.push({
        implementation: factory.name,
        epsilon: epsilon.toFixed(1),
        "build ms": buildMs.toFixed(1),
        "nearest k=10 ms": nearestMs.toFixed(1),
        "box search ms": searchMs.toFixed(1),
        "annulus ms": annulusMs.toFixed(1),
      });
    }
  }

  console.table(rows);
}

runCase(2, 3_000);
runCase(3, 1_500);
runCase(4, 800);
