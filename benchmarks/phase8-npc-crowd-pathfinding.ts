import {
  CrowdPathfindingSolver,
  CrowdSimulation,
  Navmesh,
  NavmeshRouter,
} from "../src/applications/npc-crowd-pathfinding/index.ts";
import type {
  CrowdPoint,
  NavmeshTriangleInput,
} from "../src/applications/npc-crowd-pathfinding/index.ts";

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

function gridTriangles(columns: number, rows: number, width: number, height: number): NavmeshTriangleInput[] {
  const triangles: NavmeshTriangleInput[] = [];
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const x0 = column * width;
      const y0 = row * height;
      const x1 = x0 + width;
      const y1 = y0 + height;
      triangles.push({ vertices: [[x0, y0], [x1, y0], [x1, y1]] });
      triangles.push({ vertices: [[x0, y0], [x1, y1], [x0, y1]] });
    }
  }
  return triangles;
}

const columns = Math.max(4, Number(process.argv[2] ?? 16));
const rows = Math.max(3, Number(process.argv[3] ?? 10));
const agentCount = Math.max(8, Number(process.argv[4] ?? 80));
const ticks = Math.max(10, Number(process.argv[5] ?? 120));
const cellSize = 2;
const triangleCount = columns * rows * 2;

const triangles = gridTriangles(columns, rows, cellSize, cellSize);
const buildStart = performance.now();
const navmesh = Navmesh.fromTriangles(triangles);
const buildMs = performance.now() - buildStart;
console.log(
  `Crowd pathfinding benchmark: ${columns}x${rows} cells (${triangleCount} triangles), ${agentCount} agents, ${ticks} ticks`,
);
console.log(
  `navmesh build ${buildMs.toFixed(1)}ms cells=${navmesh.cellCount} portals=${navmesh.portalCount} valid=${navmesh.validate() === true}`,
);

const random = seeded(0xa16);
const width = columns * cellSize;
const height = rows * cellSize;
const randomPoint = (): CrowdPoint => [
  0.5 + random() * (width - 1),
  0.5 + random() * (height - 1),
];

const router = new NavmeshRouter(navmesh, { flowFieldCacheSize: 64 });
router.buildLandmarks(8);
for (const algorithm of ["astar", "alt"] as const) {
  const queries = 150;
  let found = 0;
  let totalLength = 0;
  let expanded = 0;
  const elapsed = milliseconds(() => {
    for (let index = 0; index < queries; index++) {
      const result = router.route(randomPoint(), randomPoint(), { algorithm });
      if (result.found) {
        found++;
        totalLength += result.length;
        expanded += result.stats.expanded;
      }
    }
  });
  console.log(
    `${algorithm.padEnd(5)} queries=${queries} found=${found} avgLen=${(totalLength / Math.max(1, found)).toFixed(2)} avgExpanded=${(expanded / queries).toFixed(1)} ${elapsed.toFixed(1)}ms (${(queries / (elapsed / 1000)).toFixed(0)} q/s)`,
  );
}

const fieldCount = Math.min(40, navmesh.cellCount);
let flowTime = 0;
const flowQueries = 200;
const flowMs = milliseconds(() => {
  flowTime = 0;
  const start = performance.now();
  for (let index = 0; index < fieldCount; index++) {
    router.flowField(index % navmesh.cellCount);
  }
  const built = performance.now();
  let samples = 0;
  for (let index = 0; index < flowQueries; index++) {
    const point = randomPoint();
    const info = router.flowField(random() * 0 + (index % fieldCount)).sample(point);
    if (info !== undefined) {
      samples += info.direction[0] === 0 && info.direction[1] === 0 ? 0 : 1;
    }
  }
  flowTime = performance.now() - built;
  void samples;
});
console.log(
  `flow fields built=${fieldCount} in ${(flowMs - flowTime).toFixed(1)}ms, ${flowQueries} cached lookups in ${flowTime.toFixed(1)}ms, cache=${router.flowFieldCacheSize} builds=${router.flowFieldBuilds} valid=${router.validate() === true}`,
);

const simulation = new CrowdSimulation(navmesh, router, {
  dt: 0.1,
  seed: 0xa16,
  flowFieldThreshold: 6,
  replanBudget: 24,
  maxNeighbors: 10,
  neighborMargin: 1.5,
  neighborPadding: 0.5,
  initialReplanSpread: 0.5,
});
const half = Math.floor(agentCount / 2);
for (let index = 0; index < agentCount; index++) {
  const fromLeft = index < half;
  const lane = (index % Math.max(1, Math.min(rows * 2, 16))) / Math.max(1, Math.min(rows * 2, 16));
  const x = fromLeft ? 0.5 : width - 0.5;
  const y = 0.5 + lane * (height - 1);
  // Two shared exit regions (one per stream) exercise flow-field caching while
  // the crowds still pass through each other across the plaza.
  const goalX = fromLeft ? width - 0.5 : 0.5;
  const goalY = height / 2 + ((index % 2) - 0.5) * 0.4;
  simulation.addAgent({
    id: index + 1,
    position: [x, y],
    goal: [goalX, goalY],
    radius: 0.35 + (index % 3) * 0.05,
    maxSpeed: 2.6 + (index % 4) * 0.25,
  });
}
let lastStats = simulation.lastStats;
const simMs = milliseconds(() => {
  lastStats = simulation.advance(ticks);
});
console.log(
  `crowd hash ${ticks} ticks ${simMs.toFixed(1)}ms arrivals=${lastStats.arrivedAgents}/${agentCount} replans=${lastStats.replans} flowUses=${lastStats.flowFieldUses} flowBuilds=${lastStats.flowFieldBuilds} stuck=${lastStats.stuckEvents} maxOverlap=${lastStats.maxOverlap.toFixed(4)} maxWallPen=${lastStats.maxWallPenetration.toFixed(4)} valid=${simulation.validate() === true}`,
);

const tprSimulation = new CrowdSimulation(navmesh, new NavmeshRouter(navmesh), {
  dt: 0.1,
  seed: 0xa16,
  spatial: { kind: "tpr", hazardHorizon: 0.5 },
  flowFieldThreshold: 0,
  replanBudget: 16,
  neighborMargin: 1.5,
  neighborPadding: 0.5,
  initialReplanSpread: 0.5,
});
for (let index = 0; index < Math.min(agentCount, 40); index++) {
  const x = 1 + random() * (width - 2);
  const y = 1 + random() * (height - 2);
  tprSimulation.addAgent({
    id: index + 1,
    position: [x, y],
    goal: [width - x, height - y],
    radius: 0.35,
    maxSpeed: 2.5,
  });
}
let tprStats = tprSimulation.lastStats;
const tprMs = milliseconds(() => {
  tprStats = tprSimulation.advance(Math.min(ticks, 60));
});
console.log(
  `crowd tpr  ticks=${Math.min(ticks, 60)} ${tprMs.toFixed(1)}ms arrivals=${tprStats.arrivedAgents}/${Math.min(agentCount, 40)} neighborsExamined=${tprStats.neighborsExamined} valid=${tprSimulation.validate() === true}`,
);

const solver = new CrowdPathfindingSolver({ triangles }, {
  dt: 0.1,
  flowFieldThreshold: 4,
  replanBudget: 16,
});
const solverMs = milliseconds(() => {
  for (let index = 0; index < 12; index++) {
    solver.addAgent({
      id: index + 1,
      position: [0.5 + (index % 4), 0.5 + Math.floor(index / 4)],
      goal: [width - 0.5, height - 0.5],
      radius: 0.35,
      maxSpeed: 3,
    });
  }
  solver.advance(30);
});
console.log(
  `solver composite ${solverMs.toFixed(1)}ms agents=${solver.agents().length} valid=${solver.validate() === true}`,
);
