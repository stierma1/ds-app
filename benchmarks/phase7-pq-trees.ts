import {
  AdjacencyList,
  hasConsecutiveOnes,
  isIntervalGraph,
  PCTree,
  PQTree,
  testPlanarity,
} from "../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function randomInt(random: () => number, min: number, max: number): number {
  return min + Math.floor(random() * (max - min + 1));
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function intervalGraph(
  random: () => number,
  count: number,
): AdjacencyList {
  const graph = new AdjacencyList();
  const starts = new Array<number>(count);
  const ends = new Array<number>(count);
  for (let vertex = 0; vertex < count; vertex++) {
    const start = randomInt(random, 0, 100_000);
    starts[vertex] = start;
    ends[vertex] = start + randomInt(random, 1, 500);
    graph.addVertex(vertex);
  }
  for (let from = 0; from < count; from++) {
    for (let to = from + 1; to < count; to++) {
      if (
        (starts[from] as number) <= (ends[to] as number) &&
        (starts[to] as number) <= (ends[from] as number)
      ) {
        graph.addEdge(from, to);
      }
    }
  }
  return graph;
}

function planarGrid(rows: number, columns: number): AdjacencyList {
  const graph = new AdjacencyList();
  for (let vertex = 0; vertex < rows * columns; vertex++) {
    graph.addVertex(vertex);
  }
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const vertex = row * columns + column;
      if (column + 1 < columns) {
        graph.addEdge(vertex, vertex + 1);
      }
      if (row + 1 < rows) {
        graph.addEdge(vertex, vertex + columns);
      }
    }
  }
  return graph;
}

function wheel(rim: number): AdjacencyList {
  const graph = new AdjacencyList();
  for (let vertex = 0; vertex <= rim; vertex++) {
    graph.addVertex(vertex);
  }
  for (let index = 0; index < rim; index++) {
    graph.addEdge(0, index + 1);
    graph.addEdge(index + 1, ((index + 1) % rim) + 1);
  }
  return graph;
}

function run(): void {
  const random = seeded(0x32_0007);
  console.log("\nPart 32 PQ/PC trees and recognition");
  let sink = 0;

  const universe = 2000;
  const reductions = 400;
  let pq!: PQTree;
  const pqBuildMs = milliseconds(() => {
    pq = new PQTree(universe);
  });
  const constraints = Array.from({ length: reductions }, () => {
    const start = randomInt(random, 0, universe - 1);
    const room = Math.min(60, universe - start);
    const length = room < 2 ? room : randomInt(random, 2, room);
    return Array.from({ length }, (_, offset) => start + offset);
  });
  const pqReduceMs = milliseconds(() => {
    for (const constraint of constraints) {
      if (!pq.reduce(constraint)) {
        break;
      }
    }
  });
  const pqFrontierMs = milliseconds(() => {
    sink += pq.frontier().length;
  });
  const pqCountMs = milliseconds(() => {
    sink += Number(pq.permutationCount % 7n);
  });
  const pqValidateMs = milliseconds(() => {
    if (pq.validate() !== true) {
      throw new Error("PQTree failed validation");
    }
  });
  console.log(`\nPQTree n=${universe}, reductions=${constraints.length}`);
  console.table([
    {
      "build ms": pqBuildMs.toFixed(2),
      "reduce ms": pqReduceMs.toFixed(2),
      "frontier ms": pqFrontierMs.toFixed(2),
      "count ms": pqCountMs.toFixed(2),
      "validate ms": pqValidateMs.toFixed(2),
      null: String(pq.isNull()),
      "sink % 7": String(sink % 7),
    },
  ]);

  const pcUniverse = 220;
  const pcReductions = 30;
  let pc!: PCTree;
  const pcBuildMs = milliseconds(() => {
    pc = new PCTree(pcUniverse);
  });
  const pcConstraints = Array.from({ length: pcReductions }, () => {
    const start = randomInt(random, 0, pcUniverse - 1);
    const length = randomInt(random, 2, Math.min(20, pcUniverse - start));
    return Array.from({ length }, (_, offset) => (start + offset) % pcUniverse);
  });
  const pcReduceMs = milliseconds(() => {
    for (const constraint of pcConstraints) {
      if (!pc.reduce(constraint)) {
        break;
      }
    }
  });
  const pcFrontierMs = milliseconds(() => {
    sink += pc.frontier().length;
  });
  const pcCountMs = milliseconds(() => {
    sink += Number(pc.permutationCount % 7n);
  });
  const pcValidateMs = milliseconds(() => {
    if (pc.validate() !== true) {
      throw new Error("PCTree failed validation");
    }
  });
  console.log(`\nPCTree n=${pcUniverse}, reductions=${pcConstraints.length}`);
  console.table([
    {
      "build ms": pcBuildMs.toFixed(2),
      "reduce ms": pcReduceMs.toFixed(2),
      "frontier ms": pcFrontierMs.toFixed(2),
      "count ms": pcCountMs.toFixed(2),
      "validate ms": pcValidateMs.toFixed(2),
      null: String(pc.isNull()),
      "sink % 7": String(sink % 7),
    },
  ]);

  const columns = 1200;
  const columnOrder = Array.from({ length: columns }, (_, column) => column);
  for (let index = columns - 1; index > 0; index--) {
    const swap = randomInt(random, 0, index);
    [columnOrder[index], columnOrder[swap]] = [
      columnOrder[swap] as number,
      columnOrder[index] as number,
    ];
  }
  const rows = Array.from({ length: 300 }, () => {
    const start = randomInt(random, 0, columns - 2);
    const length = randomInt(random, 2, Math.min(80, columns - start));
    return columnOrder.slice(start, start + length);
  });
  let order: number[] | undefined;
  const consecutiveMs = milliseconds(() => {
    order = hasConsecutiveOnes(rows, columns);
  });
  console.log(`\nhasConsecutiveOnes rows=${rows.length}, columns=${columns}`);
  console.table([
    {
      "time ms": consecutiveMs.toFixed(2),
      solved: String(order !== undefined),
      "order length": String(order?.length ?? 0),
    },
  ]);

  const intervalVertices = 500;
  const interval = intervalGraph(random, intervalVertices);
  let intervalResult = false;
  const intervalMs = milliseconds(() => {
    intervalResult = isIntervalGraph(interval);
  });
  console.log(`\nisIntervalGraph V=${intervalVertices}, E=${interval.size}`);
  console.table([
    {
      "time ms": intervalMs.toFixed(2),
      interval: String(intervalResult),
    },
  ]);

  const gridGraph = planarGrid(36, 36);
  let gridPlanar = false;
  const gridMs = milliseconds(() => {
    const result = testPlanarity(gridGraph);
    gridPlanar = result.planar && result.embedding?.validate() === true;
  });
  console.log(`\ntestPlanarity grid V=${gridGraph.order}, E=${gridGraph.size}`);
  console.table([
    {
      "time ms": gridMs.toFixed(2),
      planar: String(gridPlanar),
    },
  ]);

  const wheelGraph = wheel(1000);
  let wheelPlanar = false;
  const wheelMs = milliseconds(() => {
    const result = testPlanarity(wheelGraph);
    wheelPlanar = result.planar && result.embedding?.validate() === true;
  });
  console.log(`\ntestPlanarity wheel V=${wheelGraph.order}, E=${wheelGraph.size}`);
  console.table([
    {
      "time ms": wheelMs.toFixed(2),
      planar: String(wheelPlanar),
    },
  ]);

  // Degree scaling: a hub of degree 10^5 used to cost Θ(deg²) in the rotation
  // builder; it should now track the 1000-rim wheel linearly.
  const bigWheel = wheel(100_000);
  let bigWheelPlanar = false;
  const bigWheelMs = milliseconds(() => {
    bigWheelPlanar = testPlanarity(bigWheel).planar;
  });
  console.log(`
testPlanarity wheel V=${bigWheel.order}, E=${bigWheel.size}`);
  console.table([
    {
      "time ms": bigWheelMs.toFixed(2),
      planar: String(bigWheelPlanar),
    },
  ]);

  // Many small components: 4096 disjoint copies of K8 used to
  // cost Θ(V²) in Bron-Kerbosch; maximum cardinality search is O(V + E).
  const cliqueGraph = new AdjacencyList();
  const cliqueSize = 8;
  const cliqueCopies = 4096;
  for (let vertex = 0; vertex < cliqueSize * cliqueCopies; vertex++) {
    cliqueGraph.addVertex(vertex);
  }
  for (let copy = 0; copy < cliqueCopies; copy++) {
    for (let a = 0; a < cliqueSize; a++) {
      for (let b = a + 1; b < cliqueSize; b++) {
        cliqueGraph.addEdge(copy * cliqueSize + a, copy * cliqueSize + b);
      }
    }
  }
  let cliqueInterval = false;
  const cliqueMs = milliseconds(() => {
    cliqueInterval = isIntervalGraph(cliqueGraph);
  });
  console.log(
    `\nisIntervalGraph ${cliqueCopies} × K${cliqueSize}, V=${cliqueGraph.order}, E=${cliqueGraph.size}`,
  );
  console.table([
    {
      "time ms": cliqueMs.toFixed(2),
      interval: String(cliqueInterval),
    },
  ]);
}

run();
