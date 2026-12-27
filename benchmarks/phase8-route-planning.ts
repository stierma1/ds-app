import { Router } from "../src/applications/route-planning/index.ts";
import type { RouteAlgorithm } from "../src/applications/route-planning/index.ts";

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

function makeRoadGrid(side: number): {
  nodes: Array<{ id: string; point: [number, number] }>;
  edges: Array<{ id: string; from: string; to: string; travelTime: number }>;
} {
  const random = seeded(0xa14);
  const nodes: Array<{ id: string; point: [number, number] }> = [];
  for (let row = 0; row < side; row++) {
    for (let col = 0; col < side; col++) {
      nodes.push({
        id: `n${row}_${col}`,
        point: [13.0 + col * 0.004, 52.4 + row * 0.004],
      });
    }
  }
  const edges: Array<{ id: string; from: string; to: string; travelTime: number }> = [];
  const add = (a: string, b: string, base: number): void => {
    const travelTime = base * (0.75 + random() * 0.5);
    edges.push({ id: `${a}->${b}`, from: a, to: b, travelTime });
  };
  for (let row = 0; row < side; row++) {
    for (let col = 0; col < side; col++) {
      const id = `n${row}_${col}`;
      if (col + 1 < side) {
        add(id, `n${row}_${col + 1}`, 6);
        add(`n${row}_${col + 1}`, id, 6);
      }
      if (row + 1 < side) {
        add(id, `n${row + 1}_${col}`, 7);
        add(`n${row + 1}_${col}`, id, 7);
      }
      if (col + 1 < side && row + 1 < side) {
        add(id, `n${row + 1}_${col + 1}`, 9);
        add(`n${row + 1}_${col + 1}`, id, 9);
      }
    }
  }
  return { nodes, edges };
}

const side = Math.max(4, Number(process.argv[2] ?? 18));
const queryCount = Math.max(5, Number(process.argv[3] ?? 30));
const { nodes, edges } = makeRoadGrid(side);
let router = new Router({ nodes, edges });
console.log(
  `Route-planning benchmark: ${side}x${side} grid, ${nodes.length} nodes, ${edges.length} edges, ${queryCount} queries`,
);

let elapsed = milliseconds(() => {
  router.buildLandmarks({ landmarks: 8 });
});
console.log(
  `ALT preprocessing: ${elapsed.toFixed(1)}ms, landmarks=${router.landmarks?.landmarks.length ?? 0}`,
);
elapsed = milliseconds(() => {
  router.buildContractionHierarchy();
});
const hierarchyStats = router.hierarchyStats;
console.log(
  `CH preprocessing: ${elapsed.toFixed(1)}ms, shortcuts=${hierarchyStats?.shortcuts ?? 0}, arcs=${router.hierarchy?.arcs.length ?? 0}`,
);
console.log(`Router validate: ${String(router.validate())}`);

const random = seeded(0xbeef);
const queries: Array<{ start: string; end: string }> = [];
while (queries.length < queryCount) {
  const start = nodes[Math.floor(random() * nodes.length)].id;
  const end = nodes[Math.floor(random() * nodes.length)].id;
  if (start !== end) {
    queries.push({ start, end });
  }
}

const algorithms: RouteAlgorithm[] = [
  "dijkstra",
  "a-star",
  "bidirectional",
  "alt",
  "contraction-hierarchy",
];
const reference = queries.map((query) =>
  router.route(query.start, query.end, { algorithm: "dijkstra" })
);
for (let index = 0; index < algorithms.length; index++) {
  const algorithm = algorithms[index] as RouteAlgorithm;
  let settled = 0;
  let totalMs = 0;
  let valid = true;
  let checksum = 0;
  for (let q = 0; q < queries.length; q++) {
    const query = queries[q];
    const startTime = performance.now();
    const result = router.route(query.start, query.end, { algorithm });
    totalMs += performance.now() - startTime;
    settled += result.stats.settled;
    checksum += result.found ? result.travelTime : 0;
    const expected = reference[q];
    if (result.found !== expected.found) {
      valid = false;
    } else if (
      result.found &&
      Math.abs(result.travelTime - expected.travelTime) > 1e-6
    ) {
      valid = false;
    }
  }
  const avgMs = totalMs / queries.length;
  const qps = totalMs > 0 ? (queries.length * 1000) / totalMs : Infinity;
  console.log(
    `${algorithm.padEnd(24)} avg=${avgMs.toFixed(3)}ms qps=${qps.toFixed(0).padStart(7)} avgSettled=${(settled / queries.length).toFixed(1).padStart(8)} valid=${valid} checksum=${checksum.toFixed(3)}`,
  );
}

const snapPoint: [number, number] = [13.0 + 3.37 * 0.004, 52.4 + 5.61 * 0.004];
let snapMs = 0;
for (let index = 0; index < 2000; index++) {
  const start = performance.now();
  router.snap(snapPoint);
  snapMs += performance.now() - start;
}
console.log(`snap: ${((snapMs / 2000) * 1000).toFixed(1)}µs/query`);

const origin = nodes[Math.floor(nodes.length / 2)].point;
const budget = 120;
const iso = router.isochrone(origin, budget);
console.log(
  `isochrone: budget=${budget}s nodes=${iso.nodes.length} edges=${iso.edges.length} frontier=${iso.frontier.length} settled=${iso.settled}`,
);
