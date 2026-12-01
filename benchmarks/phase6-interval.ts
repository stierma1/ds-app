import {
  AugmentedIntervalTree,
  FenwickTree,
  IntervalTree,
  PrioritySearchTree,
  RangeMinimumQuery,
  RangeTree,
  SegmentTree,
  SparseTable,
} from "../src/index.ts";
import type { Interval } from "../src/index.ts";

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

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function run(size: number): void {
  const random = seeded(0x17_0000 + size);
  const intervals: Array<[Interval, number]> = [];
  const points: Array<{ x: number; y: number; value: number }> = [];
  const keys: Array<[number, number]> = [];
  const values: number[] = [];
  for (let index = 0; index < size; index++) {
    const lo = randomInt(random, 0, size * 4);
    const hi = lo + randomInt(random, 0, 80);
    intervals.push([{ lo, hi }, index]);
    points.push({
      x: randomInt(random, 0, size * 4),
      y: randomInt(random, 0, size * 4),
      value: index,
    });
    keys.push([randomInt(random, 0, size * 4), index]);
    values.push(randomInt(random, -100, 100));
  }
  const intervalQueries = Array.from({ length: 300 }, () =>
    randomInt(random, 0, size * 4),
  );
  const windowQueries = Array.from({ length: 300 }, () => {
    const lo = randomInt(random, 0, size * 4);
    return {
      lo,
      hi: lo + randomInt(random, 0, size),
    };
  });
  const indexQueries = Array.from({ length: 300 }, () => {
    const lo = randomInt(random, 0, size - 1);
    return {
      lo,
      hi: randomInt(random, lo + 1, size),
    };
  });
  const threeSided = Array.from({ length: 300 }, () => {
    const xMin = randomInt(random, 0, size * 4);
    return {
      xMin,
      xMax: xMin + randomInt(random, 0, size),
      yMax: randomInt(random, 0, size * 4),
    };
  });

  const centered = new IntervalTree<number>();
  const augmented = new AugmentedIntervalTree<number>({ seed: 17 });
  for (const [interval, value] of intervals) {
    centered.insert(interval, value);
    augmented.insert(interval, value);
  }
  const segment = new SegmentTree<number>();
  segment.build(values);
  const fenwick = new FenwickTree<number>(values);
  const sparse = new SparseTable<number>(values);
  const rmq = new RangeMinimumQuery<number>(values);
  const range = new RangeTree<number>();
  range.build(keys);
  const priority = new PrioritySearchTree<number>({ seed: 19 });
  for (const point of points) {
    priority.insert(point.x, point.y, point.value);
  }

  // Warm the lazily rebuilt centered tree and the range tree's sorted view.
  centered.stab(0);
  range.range(0, 0);

  const centeredMs = milliseconds(() => {
    for (const point of intervalQueries) {
      centered.stab(point);
    }
  });
  const naiveStabMs = milliseconds(() => {
    for (const point of intervalQueries) {
      intervals.filter(
        ([interval]) => interval.lo <= point && point <= interval.hi,
      );
    }
  });
  const augmentedMs = milliseconds(() => {
    for (const point of intervalQueries) {
      augmented.stab(point);
    }
  });

  const segmentMs = milliseconds(() => {
    for (const query of indexQueries) {
      segment.query(query.lo, query.hi);
    }
  });
  const naiveFoldMs = milliseconds(() => {
    for (const query of indexQueries) {
      values.slice(query.lo, query.hi).reduce((total, value) => total + value, 0);
    }
  });

  const fenwickMs = milliseconds(() => {
    for (const query of indexQueries) {
      fenwick.query(query.lo, query.hi);
    }
  });
  const sparseMs = milliseconds(() => {
    for (const query of indexQueries) {
      sparse.query(query.lo, query.hi);
    }
  });
  const rmqMs = milliseconds(() => {
    for (const query of indexQueries) {
      rmq.query(query.lo, query.hi);
    }
  });

  const rangeMs = milliseconds(() => {
    for (const query of windowQueries) {
      range.range(query.lo, query.hi);
    }
  });
  const naiveRangeMs = milliseconds(() => {
    for (const query of windowQueries) {
      keys.filter(([key]) => key >= query.lo && key <= query.hi);
    }
  });

  const priorityMs = milliseconds(() => {
    for (const query of threeSided) {
      priority.query3Sided(query.xMin, query.xMax, query.yMax);
    }
  });
  const naivePriorityMs = milliseconds(() => {
    for (const query of threeSided) {
      points.filter(
        (point) =>
          point.x >= query.xMin &&
          point.x <= query.xMax &&
          point.y <= query.yMax,
      );
    }
  });

  console.log(`\nPart 17 structures, n = ${size}, 300 queries per operation`);
  console.table([
    {
      operation: "stab",
      "centered ms": centeredMs.toFixed(1),
      "augmented ms": augmentedMs.toFixed(1),
      "linear ms": naiveStabMs.toFixed(1),
    },
    {
      operation: "range aggregate",
      "SegmentTree ms": segmentMs.toFixed(1),
      "Fenwick ms": fenwickMs.toFixed(1),
      "SparseTable ms": sparseMs.toFixed(1),
      "RMQ ms": rmqMs.toFixed(1),
      "linear fold ms": naiveFoldMs.toFixed(1),
    },
    {
      operation: "closed key range",
      "RangeTree ms": rangeMs.toFixed(1),
      "linear ms": naiveRangeMs.toFixed(1),
      "three-sided ms": priorityMs.toFixed(1),
      "naive three-sided ms": naivePriorityMs.toFixed(1),
    },
  ]);
}

run(2_000);
run(8_000);
