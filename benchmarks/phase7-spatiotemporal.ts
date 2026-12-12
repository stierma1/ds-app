import {
  HistoricalRTree,
  TPRStarTree,
  TPRTree,
  ThreeDRTree,
} from "../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomBetween(random: () => number, min: number, max: number): number {
  return min + random() * (max - min);
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function randomBounds(random: () => number, dimensions: number): {
  min: number[];
  max: number[];
} {
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const first = randomBetween(random, -200, 200);
    const second = randomBetween(random, -200, 200);
    min[axis] = Math.min(first, second);
    max[axis] = Math.max(first, second);
    if (min[axis] === max[axis]) {
      max[axis] = (min[axis] as number) + 1;
    }
  }
  return { min, max };
}

function run(): void {
  const random = seeded(0x33_0007);
  let sink = 0;

  for (const [name, build] of [
    [
      "TPRTree",
      (): TPRTree<number> => new TPRTree<number>({ dimensions: 2, horizon: 60 }),
    ],
    [
      "TPRStarTree",
      (): TPRStarTree<number> =>
        new TPRStarTree<number>({ dimensions: 2, horizon: 60 }),
    ],
  ] as const) {
    const count = name === "TPRTree" ? 5000 : 3000;
    let tree!: TPRTree<number>;
    const insertMs = milliseconds(() => {
      tree = build();
      for (let id = 0; id < count; id++) {
        tree.insert(
          id,
          id,
          [randomBetween(random, -100, 100), randomBetween(random, -100, 100)],
          [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
        );
      }
    });
    const searchMs = milliseconds(() => {
      for (let query = 0; query < 1000; query++) {
        sink += tree.searchAt(
          randomBounds(random, 2),
          randomBetween(random, 0, 60),
        ).length;
      }
      for (let query = 0; query < 500; query++) {
        const from = randomBetween(random, 0, 40);
        sink += tree.searchDuring(
          randomBounds(random, 2),
          from,
          from + randomBetween(random, 0, 20),
        ).length;
      }
    });
    const nearestMs = milliseconds(() => {
      for (let query = 0; query < 1000; query++) {
        sink += tree.nearestAt(
          [randomBetween(random, -100, 100), randomBetween(random, -100, 100)],
          randomBetween(random, 0, 60),
          5,
        ).length;
      }
    });
    const advanceMs = milliseconds(() => {
      tree.advance(30);
    });
    const validateMs = milliseconds(() => {
      if (tree.validate() !== true) {
        throw new Error(`${name} failed validation`);
      }
    });
    console.log(`\n${name} n=${count}`);
    console.table([
      {
        "insert ms": insertMs.toFixed(1),
        "search ms": searchMs.toFixed(1),
        "nearest ms": nearestMs.toFixed(1),
        "advance ms": advanceMs.toFixed(1),
        "validate ms": validateMs.toFixed(1),
        "sink % 7": String(sink % 7),
      },
    ]);
  }

  const historyCount = 2000;
  let history!: HistoricalRTree<number>;
  const historyInsertMs = milliseconds(() => {
    history = new HistoricalRTree<number>({ dimensions: 2, horizon: 60 });
    for (let id = 0; id < historyCount; id++) {
      history.insert(
        id,
        id,
        [randomBetween(random, -100, 100), randomBetween(random, -100, 100)],
        [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
      );
    }
  });
  const historyAdvanceMs = milliseconds(() => {
    for (let step = 0; step < 10; step++) {
      history.advance((step + 1) * 5);
      for (let id = 0; id < historyCount; id += 4) {
        history.update(
          id,
          [randomBetween(random, -100, 100), randomBetween(random, -100, 100)],
          [randomBetween(random, -1, 1), randomBetween(random, -1, 1)],
        );
      }
      for (let id = step; id < historyCount; id += 17) {
        history.delete(id);
      }
    }
  });
  const historyQueryMs = milliseconds(() => {
    for (let query = 0; query < 500; query++) {
      sink += history.searchAt(
        randomBounds(random, 2),
        randomBetween(random, 0, 50),
      ).length;
      sink += history.nearestAt(
        [randomBetween(random, -100, 100), randomBetween(random, -100, 100)],
        randomBetween(random, 0, 50),
        3,
      ).length;
    }
  });
  const historyValidateMs = milliseconds(() => {
    if (history.validate() !== true) {
      throw new Error("HistoricalRTree failed validation");
    }
  });
  console.log(`\nHistoricalRTree n=${historyCount}, versions=11`);
  console.table([
    {
      "insert ms": historyInsertMs.toFixed(1),
      "advance+update ms": historyAdvanceMs.toFixed(1),
      "query ms": historyQueryMs.toFixed(1),
      "validate ms": historyValidateMs.toFixed(1),
      "sink % 7": String(sink % 7),
    },
  ]);

  const trajectoryCount = 1000;
  const samplesPerTrajectory = 20;
  let trajectories!: ThreeDRTree<number>;
  const trajectoryInsertMs = milliseconds(() => {
    trajectories = new ThreeDRTree<number>({ dimensions: 2 });
    for (let id = 0; id < trajectoryCount; id++) {
      const samples: Array<{ time: number; position: number[] }> = [];
      let x = randomBetween(random, -100, 100);
      let y = randomBetween(random, -100, 100);
      for (let step = 0; step < samplesPerTrajectory; step++) {
        samples.push({ time: step, position: [x, y] });
        x += randomBetween(random, -5, 5);
        y += randomBetween(random, -5, 5);
      }
      trajectories.insert(id, id, samples);
    }
  });
  const trajectoryQueryMs = milliseconds(() => {
    for (let query = 0; query < 500; query++) {
      const time = randomBetween(random, 0, samplesPerTrajectory - 1);
      sink += trajectories.searchAt(randomBounds(random, 2), time).length;
      const from = randomBetween(random, 0, samplesPerTrajectory - 2);
      sink += trajectories.searchDuring(
        randomBounds(random, 2),
        from,
        from + randomBetween(random, 0, 5),
      ).length;
    }
  });
  const trajectoryValidateMs = milliseconds(() => {
    if (trajectories.validate() !== true) {
      throw new Error("ThreeDRTree failed validation");
    }
  });
  console.log(
    `\nThreeDRTree trajectories=${trajectoryCount}, samples=${samplesPerTrajectory}`,
  );
  console.table([
    {
      "insert ms": trajectoryInsertMs.toFixed(1),
      "query ms": trajectoryQueryMs.toFixed(1),
      "validate ms": trajectoryValidateMs.toFixed(1),
      "sink % 7": String(sink % 7),
    },
  ]);
}

run();
