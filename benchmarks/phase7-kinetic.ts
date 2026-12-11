import {
  KineticConvexHull,
  KineticHeap,
  KineticSortedList,
  KineticTournament,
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

function run(): void {
  const random = seeded(0x31_0007);
  console.log("\nPart 31 kinetic structures");
  let sink = 0;

  const sortedCount = 2000;
  let sorted!: KineticSortedList<number>;
  const sortedInsertMs = milliseconds(() => {
    sorted = new KineticSortedList<number>({ dimensions: 1 });
    for (let id = 0; id < sortedCount; id++) {
      sorted.insert(
        id,
        [[randomBetween(random, -1000, 1000), randomBetween(random, -1, 1)]],
      );
    }
  });
  const sortedAdvanceMs = milliseconds(() => {
    sink += sorted.advance(200);
  });
  const sortedValidateMs = milliseconds(() => {
    if (sorted.validate() !== true) {
      throw new Error("KineticSortedList failed validation");
    }
  });
  console.log(`\nKineticSortedList n=${sortedCount}, advance to t=200`);
  console.table([
    {
      "insert ms": sortedInsertMs.toFixed(1),
      "advance ms": sortedAdvanceMs.toFixed(1),
      "validate ms": sortedValidateMs.toFixed(1),
      events: String(sorted.processedEvents),
      pending: String(sorted.pendingEvents),
      "sink % 7": String(sink % 7),
    },
  ]);

  const heapCount = 20_000;
  let tournament!: KineticTournament<number>;
  const tournamentInsertMs = milliseconds(() => {
    tournament = new KineticTournament<number>({ dimensions: 1 });
    for (let id = 0; id < heapCount; id++) {
      tournament.insert(
        id,
        [[randomBetween(random, -1000, 1000), randomBetween(random, -1, 1)]],
      );
    }
  });
  const tournamentAdvanceMs = milliseconds(() => {
    sink += tournament.advance(200);
  });
  const tournamentValidateMs = milliseconds(() => {
    if (tournament.validate() !== true) {
      throw new Error("KineticTournament failed validation");
    }
  });
  console.log(`\nKineticTournament n=${heapCount}, advance to t=200`);
  console.table([
    {
      "insert ms": tournamentInsertMs.toFixed(1),
      "advance ms": tournamentAdvanceMs.toFixed(1),
      "validate ms": tournamentValidateMs.toFixed(1),
      events: String(tournament.processedEvents),
      pending: String(tournament.pendingEvents),
    },
  ]);

  let heap!: KineticHeap<number>;
  const heapInsertMs = milliseconds(() => {
    heap = new KineticHeap<number>({ dimensions: 1 });
    for (let id = 0; id < heapCount; id++) {
      heap.insert(
        id,
        [[randomBetween(random, -1000, 1000), randomBetween(random, -1, 1)]],
      );
    }
  });
  const heapAdvanceMs = milliseconds(() => {
    sink += heap.advance(200);
  });
  const heapValidateMs = milliseconds(() => {
    if (heap.validate() !== true) {
      throw new Error("KineticHeap failed validation");
    }
  });
  console.log(`\nKineticHeap n=${heapCount}, advance to t=200`);
  console.table([
    {
      "insert ms": heapInsertMs.toFixed(1),
      "advance ms": heapAdvanceMs.toFixed(1),
      "validate ms": heapValidateMs.toFixed(1),
      events: String(heap.processedEvents),
      pending: String(heap.pendingEvents),
    },
  ]);

  const hullCount = 150;
  let hull!: KineticConvexHull<number>;
  const hullInsertMs = milliseconds(() => {
    hull = new KineticConvexHull<number>({ dimensions: 2 });
    for (let id = 0; id < hullCount; id++) {
      hull.insert(id, [
        [randomBetween(random, -100, 100), randomBetween(random, -1, 1)],
        [randomBetween(random, -100, 100), randomBetween(random, -1, 1)],
      ]);
    }
  });
  const hullAdvanceMs = milliseconds(() => {
    sink += hull.advance(20);
  });
  const hullValidateMs = milliseconds(() => {
    if (hull.validate() !== true) {
      throw new Error("KineticConvexHull failed validation");
    }
  });
  console.log(`\nKineticConvexHull n=${hullCount}, advance to t=20`);
  console.table([
    {
      "insert ms": hullInsertMs.toFixed(1),
      "advance ms": hullAdvanceMs.toFixed(1),
      "validate ms": hullValidateMs.toFixed(1),
      events: String(hull.processedEvents),
      "hull size": String(hull.hull().length),
    },
  ]);
}

run();
