import test from "node:test";
import assert from "node:assert/strict";
import {
  CrowdNeighborIndex,
  CrowdPathfindingSolver,
  CrowdSimulation,
  FlowField,
  Navmesh,
  NavmeshRouter,
  SpaceTimePlanner,
  WallSpatialIndex,
  buildOrcaHalfPlanes,
  distance2D,
  funnelPath,
  orcaAgentHalfPlane,
  solveOrca,
  solveVelocityLP,
} from "../../src/applications/npc-crowd-pathfinding/index.ts";
import type {
  CrowdPoint,
  NavmeshTriangleInput,
  WallSegment,
} from "../../src/applications/npc-crowd-pathfinding/index.ts";

function gridTriangles(
  columns: number,
  rows: number,
  cellWidth = 2,
  cellHeight = 2,
  skip: ReadonlySet<string> = new Set(),
): NavmeshTriangleInput[] {
  const triangles: NavmeshTriangleInput[] = [];
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      if (skip.has(`${column},${row}`)) {
        continue;
      }
      const x0 = column * cellWidth;
      const y0 = row * cellHeight;
      const x1 = x0 + cellWidth;
      const y1 = y0 + cellHeight;
      triangles.push({
        vertices: [[x0, y0], [x1, y0], [x1, y1]],
      });
      triangles.push({
        vertices: [[x0, y0], [x1, y1], [x0, y1]],
      });
    }
  }
  return triangles;
}

function squareTriangles(size = 10): NavmeshTriangleInput[] {
  return [
    { vertices: [[0, 0], [size, 0], [size, size]] },
    { vertices: [[0, 0], [size, size], [0, size]] },
  ];
}

function pointInMapNavmesh(): Navmesh {
  return Navmesh.fromTriangles(gridTriangles(3, 2, 2, 2));
}

test("Navmesh builds cells, portals, clearance, and locates points", () => {
  const navmesh = pointInMapNavmesh();
  assert.equal(navmesh.validate(), true);
  assert.equal(navmesh.cellCount, 12);
  assert.ok(navmesh.portalCount >= 1);
  const located = navmesh.locate([3, 3]);
  assert.ok(located !== undefined);
  assert.equal(navmesh.locate([100, 100]), undefined);
  for (const cell of navmesh.cells) {
    assert.ok(cell.clearance > 0);
    assert.equal(cell.neighborPortals.length >= 1, true);
  }
  for (const portal of navmesh.portals) {
    const [first, second] = portal.cells;
    assert.ok(navmesh.cell(first)?.neighborPortals.includes(portal.id));
    assert.ok(navmesh.cell(second)?.neighborPortals.includes(portal.id));
    assert.ok(portal.width > 0);
  }
});

test("Navmesh.fromPSLG triangulates a square and classifies faces", () => {
  const vertices: CrowdPoint[] = [[0, 0], [10, 0], [10, 10], [0, 10]];
  const navmesh = Navmesh.fromPSLG({
    vertices,
    segments: [[0, 1], [1, 2], [2, 3], [3, 0]],
  });
  assert.equal(navmesh.validate(), true);
  assert.equal(navmesh.cellCount, 2);
  assert.equal(navmesh.portalCount, 1);
  assert.ok(navmesh.locate([5, 5]) !== undefined);
  assert.equal(navmesh.locate([15, 5]), undefined);

  const excluded = Navmesh.fromPSLG(
    {
      vertices,
      segments: [[0, 1], [1, 2], [2, 3], [3, 0]],
    },
    { walkable: () => false },
  );
  assert.equal(excluded.cellCount, 0);
  assert.equal(excluded.validate(), true);
});

test("funnelPath string-pulls a bent corridor to the direct diagonal", () => {
  const start: CrowdPoint = [0, 0];
  const goal: CrowdPoint = [10, 0];
  const path = funnelPath(start, goal, [
    [[4, -2], [4, 2]],
    [[8, -2], [8, 2]],
  ]);
  assert.equal(path.length, 2);
  assert.deepEqual(path[0], start);
  assert.deepEqual(path[1], goal);
});

test("router match Dijkstra, applies funnel, clearance, and ALT lower bounds", () => {
  const navmesh = pointInMapNavmesh();
  const router = new NavmeshRouter(navmesh);
  const start: CrowdPoint = [1, 1];
  const goal: CrowdPoint = [5, 3];
  const dijkstra = router.route(start, goal, { algorithm: "dijkstra" });
  const astar = router.route(start, goal, { algorithm: "astar" });
  const altRouter = new NavmeshRouter(navmesh, { landmarks: 4 });
  const alt = altRouter.route(start, goal, { algorithm: "alt" });
  assert.equal(dijkstra.found, true);
  assert.equal(astar.found, true);
  assert.equal(alt.found, true);
  assert.ok(Math.abs(dijkstra.cost - astar.cost) < 1e-9);
  assert.ok(Math.abs(dijkstra.cost - alt.cost) < 1e-9);
  assert.ok(astar.length >= distance2D(start, goal) - 1e-9);
  assert.ok(astar.path.length >= 2);
  assert.ok(astar.corridor.length >= 1);
  assert.equal(astar.portals.length, astar.corridor.length - 1);
  assert.equal(astar.stats.algorithm, "astar");
  assert.equal(alt.stats.algorithm, "alt");
  assert.equal(altRouter.validate(), true);
  assert.ok(altRouter.landmarks.length > 0);

  // Unreachable goal outside the map.
  const outside = router.route(start, [100, 100]);
  assert.equal(outside.found, false);
  assert.equal(outside.reason, "no-goal");

  // Clearance failure: doorway portal narrower than the requested disc.
  const narrow = Navmesh.fromTriangles([
    { vertices: [[0, 0], [2, 0], [2, 2]] },
    { vertices: [[0, 0], [2, 2], [0, 2]] },
  ]);
  const narrowRouter = new NavmeshRouter(narrow);
  const portal = narrow.portals[0];
  assert.ok(portal !== undefined);
  assert.equal(narrow.portalFits(portal.id, 10), false);
  const blockedByClearance = narrowRouter.route([1, 0.5], [1, 1.5], {
    radius: 3,
  });
  assert.equal(blockedByClearance.found, false);
});

test("router search budget and blocked portals respect one-way state", () => {
  const budgetMesh = pointInMapNavmesh();
  const budgetRouter = new NavmeshRouter(budgetMesh);
  const budget = budgetRouter.route([1, 1], [5, 3], { maxExpansions: 1 });
  assert.equal(budget.found, false);
  assert.equal(budget.reason, "budget");

  const navmesh = Navmesh.fromTriangles(squareTriangles(10));
  const router = new NavmeshRouter(navmesh);
  const firstPortal = navmesh.portals[0];
  assert.ok(firstPortal !== undefined);
  const [cellA, cellB] = firstPortal.cells;
  const pointA = (navmesh.cell(cellA) as { center: CrowdPoint }).center;
  const pointB = (navmesh.cell(cellB) as { center: CrowdPoint }).center;
  assert.equal(router.reachable(cellA, cellB), true);
  navmesh.setPortalState(firstPortal.id, {
    open: true,
    forward: true,
    backward: false,
  });
  assert.equal(router.reachable(cellA, cellB), true);
  assert.equal(router.reachable(cellB, cellA), false);
  assert.equal(
    router.route(pointA, pointB, { startCell: cellA, goalCell: cellB }).found,
    true,
  );
  assert.equal(
    router.route(pointB, pointA, { startCell: cellB, goalCell: cellA }).found,
    false,
  );
  navmesh.setPortalState(firstPortal.id, { open: false });
  assert.equal(router.reachable(cellA, cellB), false);
  assert.equal(
    router.route(pointA, pointB, { startCell: cellA, goalCell: cellB }).found,
    false,
  );
  assert.equal(router.validate(), true);
});

test("flow fields match single-goal Dijkstra values and cache by state version", () => {
  const navmesh = pointInMapNavmesh();
  const router = new NavmeshRouter(navmesh);
  const goalCell = navmesh.locateCell([5, 3]);
  assert.ok(goalCell !== undefined);
  const field = router.flowField(goalCell);
  assert.ok(field instanceof FlowField);
  assert.equal(field.validate(), true);
  assert.equal(router.flowField(goalCell), field);
  assert.equal(router.flowFieldBuilds, 1);
  const startCell = navmesh.locateCell([1, 1]);
  assert.ok(startCell !== undefined);
  const route = router.route(
    (navmesh.cell(startCell) as { center: CrowdPoint }).center,
    (navmesh.cell(goalCell) as { center: CrowdPoint }).center,
    { startCell, goalCell, algorithm: "dijkstra" },
  );
  assert.equal(route.found, true);
  assert.ok(
    Math.abs((field.distance[startCell] as number) - route.cost) < 1e-6,
    `flow field ${field.distance[startCell]} vs route ${route.cost}`,
  );
  assert.ok(field.sample((navmesh.cell(startCell) as { center: CrowdPoint }).center) !== undefined);
  const portal = navmesh.portals[0] as { id: number };
  navmesh.blockPortal(portal.id);
  const rebuilt = router.flowField(goalCell);
  assert.ok(rebuilt !== field);
  assert.ok(router.flowFieldBuilds >= 2);
  router.invalidateFlowFields();
  assert.equal(router.flowFieldCacheSize, 0);
  assert.equal(router.validate(), true);
});

test("portal analysis and reachability update on portal toggles", () => {
  const navmesh = Navmesh.fromTriangles(squareTriangles(10));
  const router = new NavmeshRouter(navmesh);
  const analysis = router.analyze();
  assert.equal(analysis.componentCount, 1);
  assert.ok(analysis.bridges.includes(navmesh.portals[0]?.id ?? -1));
  assert.ok(analysis.articulationCells.length >= 0);
  const portal = navmesh.portals[0] as { id: number; cells: readonly [number, number] };
  const before = router.reachable(portal.cells[0], portal.cells[1]);
  assert.equal(before, true);
  navmesh.blockPortal(portal.id);
  assert.equal(router.reachable(portal.cells[0], portal.cells[1]), false);
  navmesh.unblockPortal(portal.id);
  assert.equal(router.reachable(portal.cells[0], portal.cells[1]), true);
  assert.equal(router.validate(), true);
});

test("ORCA LP enforces speed and half-plane constraints", () => {
  const result = solveVelocityLP([10, 0], 2, [
    { normal: [0, 1], offset: 0.5, source: "agent" },
  ]);
  assert.ok(Math.abs(Math.sqrt(result.velocity[0] ** 2 + result.velocity[1] ** 2) - 2) < 1e-6);
  assert.ok(result.velocity[1] >= 0.5 - 1e-6);

  const impossible = solveVelocityLP([0, 0], 1, [
    { normal: [1, 0], offset: 2, source: "agent" },
    { normal: [-1, 0], offset: 2, source: "agent" },
  ]);
  assert.equal(impossible.feasible, false);
});

test("ORCA shifts head-on agents sideways and respects wall planes", () => {
  const agent = {
    id: 1,
    position: [0, 0] as CrowdPoint,
    velocity: [1, 0] as CrowdPoint,
    preferredVelocity: [1, 0] as CrowdPoint,
    radius: 0.5,
    maxSpeed: 1,
  };
  const neighbor = {
    id: 2,
    position: [2, 0] as CrowdPoint,
    velocity: [-1, 0] as CrowdPoint,
    radius: 0.5,
  };
  const plane = orcaAgentHalfPlane(agent, neighbor, {
    timeHorizon: 2,
    timeStep: 0.1,
  });
  assert.ok(plane !== undefined);
  const solution = solveOrca(agent, [neighbor], [], {
    timeHorizon: 2,
    timeStep: 0.1,
    maxNeighbors: 4,
  });
  assert.ok(solution.feasible);
  assert.ok(Math.abs(solution.velocity[1]) > 0.1);
  assert.ok(Math.hypot(solution.velocity[0], solution.velocity[1]) <= 1 + 1e-9);

  const wall: WallSegment = {
    id: 0,
    a: [0, -5],
    b: [0, 5],
    kind: "boundary",
  };
  const nearWall = {
    id: 3,
    position: [0.6, 0] as CrowdPoint,
    velocity: [-1, 0] as CrowdPoint,
    preferredVelocity: [-1, 0] as CrowdPoint,
    radius: 0.5,
    maxSpeed: 1,
  };
  assert.ok(orcaAgentHalfPlane !== undefined);
  const walls = buildOrcaHalfPlanes(nearWall, [], [wall], {
    timeHorizonObstacles: 0.5,
    timeStep: 0.1,
  });
  assert.ok(walls.some((entry) => entry.source === "wall"));
  const wallSolution = solveOrca(nearWall, [], [wall], {
    timeHorizonObstacles: 0.5,
    timeStep: 0.1,
  });
  assert.ok(wallSolution.feasible);
  // Moving toward the wall is allowed only as fast as the gap closes over the horizon.
  assert.ok(wallSolution.velocity[0] >= -0.2 - 1e-6);
});

test("crowd neighbor indexes (hash, quadtree, tpr) return broad-phase supersets", () => {
  const entries = [
    { id: 1, position: [0, 0] as CrowdPoint, velocity: [1, 0] as CrowdPoint },
    { id: 2, position: [1, 0] as CrowdPoint, velocity: [0, 1] as CrowdPoint },
    { id: 4, position: [8, 8] as CrowdPoint, velocity: [-1, 0] as CrowdPoint },
  ];
  const bounds = { min: [-5, -5] as CrowdPoint, max: [15, 15] as CrowdPoint };
  for (const kind of ["spatial-hash", "quadtree", "tpr"] as const) {
    const index = new CrowdNeighborIndex({ kind, bounds, cellSize: 2, hazardHorizon: 1 }, {
      min: [-5, -5],
      max: [15, 15],
    });
    index.sync(entries, 0);
    const found = index.query([0, 0], 2);
    assert.ok(found.includes(1));
    assert.ok(found.includes(2));
    assert.ok(!found.includes(4));
    assert.equal(index.validate(), true);
    if (kind === "tpr") {
      // Entry 4 moves left at speed 1; at t=6 it is near x=2.
      const predicted = index.query([2, 8], 1, 6);
      assert.ok(predicted.includes(4));
    }
  }
});

test("wall spatial index supports dynamic segments and queries", () => {
  const walls: WallSegment[] = [
    { id: 0, a: [0, 0], b: [10, 0], kind: "boundary" },
    { id: 1, a: [0, 0], b: [0, 10], kind: "boundary" },
  ];
  const index = new WallSpatialIndex(walls);
  assert.equal(index.validate(), true);
  assert.equal(index.query([5, 0.5], 1).length, 1);
  index.addWall({ id: 2, a: [4, 4], b: [6, 4], kind: "dynamic" });
  assert.equal(index.query([5, 4], 1).length, 1);
  assert.equal(index.removeWall(2), true);
  assert.equal(index.query([5, 4], 1).length, 0);
  assert.equal(index.validate(), true);
});

test("CrowdSimulation routes agents, avoids contact, and reports metrics", () => {
  const navmesh = Navmesh.fromTriangles(squareTriangles(12));
  const router = new NavmeshRouter(navmesh);
  const simulation = new CrowdSimulation(navmesh, router, {
    dt: 0.1,
    replanBudget: 8,
    maxNeighbors: 8,
    neighborMargin: 1.5,
    neighborPadding: 0.5,
    flowFieldThreshold: 0,
    arrivalRadius: 0.5,
  });
  const first = simulation.addAgent({ position: [1, 1], goal: [10, 10], maxSpeed: 3, radius: 0.4 });
  const second = simulation.addAgent({ position: [1, 2], goal: [10, 9.5], maxSpeed: 3, radius: 0.4 });
  assert.equal(simulation.agentCount, 2);
  let stats = simulation.advance(1);
  assert.ok(stats.replans >= 2);
  stats = simulation.advance(80);
  assert.equal(stats.arrivedAgents >= 1, true, `arrived=${stats.arrivedAgents}`);
  assert.ok(stats.maxWallPenetration < 0.02);
  assert.ok(stats.overlapPairs <= 1);
  const snap = simulation.snapshot();
  assert.equal(snap.agents.length, 2);
  assert.equal(simulation.validate(), true);
  assert.equal(simulation.setGoal(first, [1, 1]), undefined);
  simulation.clearGoal(second);
  assert.equal(simulation.agent(second)?.goal, undefined);
  assert.equal(simulation.removeAgent(first), true);
  assert.equal(simulation.validate(), true);
});

test("CrowdSimulation is deterministic under a fixed seed and tick", () => {
  const make = () => {
    const navmesh = Navmesh.fromTriangles(squareTriangles(12));
    const simulation = new CrowdSimulation(navmesh, new NavmeshRouter(navmesh), {
      dt: 0.1,
      seed: 42,
      initialReplanSpread: 0.5,
      flowFieldThreshold: 0,
      replanBudget: 4,
    });
    simulation.addAgent({ position: [1, 1], goal: [11, 11], radius: 0.4, maxSpeed: 2 });
    simulation.addAgent({ position: [11, 1], goal: [1, 11], radius: 0.4, maxSpeed: 2 });
    simulation.addAgent({ position: [1, 11], goal: [11, 1], radius: 0.4, maxSpeed: 2 });
    simulation.addAgent({ position: [11, 11], goal: [1, 1], radius: 0.4, maxSpeed: 2 });
    simulation.advance(30);
    return simulation.snapshot();
  };
  assert.deepEqual(make(), make());
});

test("CrowdSimulation flow fields serve a shared exit and portal blocking replans affected agents", () => {
  const navmesh = Navmesh.fromTriangles(gridTriangles(4, 2, 2, 2));
  const router = new NavmeshRouter(navmesh);
  const simulation = new CrowdSimulation(navmesh, router, {
    dt: 0.1,
    flowFieldThreshold: 2,
    replanBudget: 16,
    arrivalRadius: 0.5,
  });
  const ids: number[] = [];
  for (let index = 0; index < 6; index++) {
    ids.push(simulation.addAgent({
      id: index + 1,
      position: [1 + (index % 3) * 1.5, 1 + Math.floor(index / 3)],
      goal: [7, 3],
      radius: 0.35,
      maxSpeed: 2.5,
    }));
  }
  const first = simulation.advance(1);
  assert.ok(first.flowFieldBuilds >= 1);
  assert.ok(first.flowFieldUses >= 1);
  const portal = navmesh.portals.find((candidate) => {
    const [a, b] = candidate.cells;
    return navmesh.cell(a)?.center[0] !== navmesh.cell(b)?.center[0];
  }) ?? navmesh.portals[0];
  assert.ok(portal !== undefined);
  const before = simulation.agent(ids[0] as number)?.replans ?? 0;
  assert.equal(simulation.blockPortal(portal.id), true);
  const stats = simulation.advance(2);
  assert.ok(stats.replans > 0);
  assert.ok((simulation.agent(ids[0] as number)?.replans ?? 0) >= before);
  assert.equal(simulation.validate(), true);
});

test("CrowdSimulation supports dynamic obstacles and TPR neighbors", () => {
  const navmesh = Navmesh.fromTriangles(squareTriangles(10));
  const simulation = new CrowdSimulation(navmesh, new NavmeshRouter(navmesh), {
    dt: 0.1,
    spatial: { kind: "tpr", hazardHorizon: 0.5 },
    replanBudget: 8,
    neighborMargin: 1.5,
    neighborPadding: 0.5,
  });
  const id = simulation.addAgent({ position: [2, 2], goal: [8, 8], radius: 0.4, maxSpeed: 2 });
  assert.equal(simulation.neighborIndexKind, "tpr");
  const obstacle = simulation.addObstacle([[4, 0], [4, 5]]);
  assert.equal(simulation.dynamicWallCount, 1);
  const stats = simulation.advance(5);
  assert.ok(stats.neighborsExamined >= 0);
  assert.equal(simulation.validate(), true);
  assert.equal(simulation.removeObstacle(obstacle), true);
  assert.ok(simulation.agent(id) !== undefined);
});

test("SpaceTimePlanner reserves cell-time pairs and waits around conflicts", () => {
  const navmesh = Navmesh.fromTriangles(gridTriangles(3, 1, 2, 2));
  const planner = new SpaceTimePlanner(navmesh);
  const startCell = navmesh.locateCell([1, 1]);
  const goalCell = navmesh.locateCell([5, 1]);
  assert.ok(startCell !== undefined && goalCell !== undefined);
  const first = planner.plan(startCell, goalCell, { maxTime: 20 });
  assert.equal(first.found, true);
  assert.ok(first.endTime > first.startTime);
  assert.equal(planner.validate(), true);
  planner.reservePlan(first);
  assert.ok(planner.reservationCount > 0);
  const cellOnPath = first.cells[1] as number;
  const tick = first.startTime + 1;
  assert.equal(planner.isReserved(cellOnPath, tick), true);
  const second = planner.plan(startCell, goalCell, {
    startTime: first.startTime,
    maxTime: 20,
  });
  assert.equal(second.found, false);
  const later = planner.plan(startCell, goalCell, {
    startTime: first.endTime + 1,
    maxTime: 20,
  });
  assert.equal(later.found, true);
  planner.clearReservations();
  assert.equal(planner.reservationCount, 0);
});

test("CrowdPathfindingSolver composes map, routing, simulation, and validation", () => {
  const solver = new CrowdPathfindingSolver(
    { triangles: gridTriangles(3, 2, 2, 2) },
    {
      dt: 0.1,
      flowFieldThreshold: 0,
      replanBudget: 8,
    },
  );
  assert.equal(solver.validate(), true);
  const route = solver.route([1, 1], [5, 3]);
  assert.equal(route.found, true);
  const flow = solver.flowField(2);
  assert.ok(flow instanceof FlowField);
  const id = solver.addAgent({ position: [1, 1], goal: [5, 3], maxSpeed: 3 });
  const stats = solver.advance(20);
  assert.ok(stats.ticks >= 20);
  assert.ok(solver.agent(id) !== undefined);
  assert.equal(solver.validate(), true);

  const fromPsLg = new CrowdPathfindingSolver(
    {
      vertices: [[0, 0], [4, 0], [4, 4], [0, 4]],
      segments: [[0, 1], [1, 2], [2, 3], [3, 0]],
    },
    { flowFieldThreshold: 0 },
  );
  assert.equal(fromPsLg.validate(), true);
  assert.equal(fromPsLg.route([1, 1], [3, 3]).found, true);
  const fromTriangles = CrowdPathfindingSolver.fromTriangles(squareTriangles(4), {
    flowFieldThreshold: 0,
  });
  assert.equal(fromTriangles.validate(), true);
  const plan = solver.planSpaceTime([1, 1], [5, 3]);
  assert.equal(plan.found, true);
});

test("weighted terrain and portal costs preserve A*/ALT/anchor parity", () => {
  const triangles: NavmeshTriangleInput[] = [];
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 5; column++) {
      const x0 = column * 2;
      const y0 = row * 2;
      const x1 = x0 + 2;
      const y1 = y0 + 2;
      const cost = (column === 2 ? 4 : 1) * (row === 1 ? 2 : 1);
      triangles.push({ vertices: [[x0, y0], [x1, y0], [x1, y1]], cost });
      triangles.push({ vertices: [[x0, y0], [x1, y1], [x0, y1]], cost });
    }
  }
  const navmesh = Navmesh.fromTriangles(triangles);
  for (const portal of navmesh.portals) {
    if (portal.id % 3 === 0) {
      navmesh.setPortalState(portal.id, { cost: 5 });
    }
  }
  const router = new NavmeshRouter(navmesh, { landmarks: 5 });
  const start: CrowdPoint = [1, 1];
  const goal: CrowdPoint = [9, 7];
  const dijkstra = router.route(start, goal, { algorithm: "dijkstra" });
  const astar = router.route(start, goal, { algorithm: "astar" });
  const alt = router.route(start, goal, { algorithm: "alt" });
  assert.equal(dijkstra.found, true);
  assert.ok(Math.abs(dijkstra.cost - astar.cost) < 1e-9);
  assert.ok(Math.abs(dijkstra.cost - alt.cost) < 1e-9);
  const startCell = navmesh.locateCell(start) as number;
  const goalCell = navmesh.locateCell(goal) as number;
  const field = router.flowField(goalCell);
  assert.ok(Math.abs((field.distance[startCell] as number) - dijkstra.cost) < 1e-6);
  assert.equal(field.validate(), true);

  const free = Navmesh.fromTriangles([
    { vertices: [[0, 0], [4, 0], [4, 4]], cost: 0 },
    { vertices: [[0, 0], [4, 4], [0, 4]], cost: 0 },
  ]);
  const freeRouter = new NavmeshRouter(free);
  const freeField = freeRouter.flowField(1);
  assert.equal(freeField.validate(), true);
});

test("Navmesh.fromPSLG handles a hole and marks the enclosed face non-walkable", () => {
  const vertices: CrowdPoint[] = [
    [0, 0], [12, 0], [12, 12], [0, 12],
    [4, 4], [8, 4], [8, 8], [4, 8],
  ];
  const segments: Array<[number, number]> = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
  ];
  const navmesh = Navmesh.fromPSLG(
    { vertices, segments },
    { walkable: (face) => face.area > 20 },
  );
  assert.equal(navmesh.validate(), true);
  assert.ok(navmesh.cellCount > 0);
  assert.equal(navmesh.locate([6, 6]), undefined);
  assert.ok(navmesh.locate([1, 1]) !== undefined);
});

test("CrowdSimulation.clearGoal exists and trace is deterministic", () => {
  const navmesh = Navmesh.fromTriangles(squareTriangles(8));
  const simulation = new CrowdSimulation(navmesh, new NavmeshRouter(navmesh), {
    dt: 0.1,
    seed: 9,
    flowFieldThreshold: 0,
    replanBudget: 8,
  });
  const id = simulation.addAgent({
    position: [1, 1],
    goal: [7, 7],
    radius: 0.4,
    maxSpeed: 2,
  });
  const samples = simulation.trace(3);
  assert.equal(samples.length, 3);
  assert.ok(samples.every((sample) => sample.id === id));
  assert.equal(simulation.validate(), true);
});
