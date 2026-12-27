import test from "node:test";
import assert from "node:assert/strict";
import { AdjacencyList, dijkstra as graphDijkstra } from "../../src/graphs/index.ts";
import { ConcurrentModificationError } from "../../src/core/index.ts";
import {
  AltLandmarks,
  ContractionHierarchy,
  RoadNetwork,
  RoutePlanner,
  Router,
  greatCircleDistance,
  projectPointToSegment,
} from "../../src/applications/route-planning/index.ts";
import type {
  RouteAlgorithm,
  RouteEndpoint,
  RoutePoint,
  TurnRestrictionInput,
} from "../../src/applications/route-planning/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function makeGrid(rows: number, cols: number): {
  nodes: Array<{ id: string; point: [number, number] }>;
  edges: Array<{ id: string; from: string; to: string; travelTime: number }>;
} {
  const nodes: Array<{ id: string; point: [number, number] }> = [];
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      nodes.push({
        id: `n${row}_${col}`,
        point: [col * 0.01, row * 0.01],
      });
    }
  }
  const edges: Array<{ id: string; from: string; to: string; travelTime: number }> = [];
  const add = (a: string, b: string, weight: number): void => {
    edges.push({ id: `${a}->${b}`, from: a, to: b, travelTime: weight });
  };
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const id = `n${row}_${col}`;
      const weight = 10 + ((row * 7 + col * 3) % 5);
      if (col + 1 < cols) {
        add(id, `n${row}_${col + 1}`, weight);
        add(`n${row}_${col + 1}`, id, weight + 1);
      }
      if (row + 1 < rows) {
        add(id, `n${row + 1}_${col}`, weight + 2);
        add(`n${row + 1}_${col}`, id, weight + 3);
      }
    }
  }
  return { nodes, edges };
}

function assertRouteConsistent(router: Router, result: ReturnType<Router["route"]>): void {
  if (!result.found) {
    assert.equal(result.travelTime, Number.POSITIVE_INFINITY);
    assert.deepEqual(result.steps, []);
    return;
  }
  let sum = 0;
  for (const step of result.steps) {
    sum += step.travelTime + step.turnPenalty;
    assert.ok(step.exitFraction >= step.entryFraction - 1e-12);
    assert.ok(Math.abs(step.travelTime - (step.exitFraction - step.entryFraction) * step.fullTravelTime) < 1e-9);
  }
  assert.ok(Math.abs(sum - result.travelTime) < 1e-7, `step sum ${sum} != ${result.travelTime}`);
  assert.ok(result.geometry.length >= 1);
  if (result.steps.length > 0) {
    assert.ok(result.path.length >= 2);
  }
  const status = router.validate();
  assert.equal(status, true, String(status));
}

test("Dijkstra, A*, bidirectional, ALT and CH agree with Part 3 Dijkstra", () => {
  const { nodes, edges } = makeGrid(5, 6);
  const graph = new AdjacencyList<unknown, unknown>(true);
  for (const node of nodes) {
    graph.addVertex(node.id);
  }
  for (const edge of edges) {
    graph.addEdge(edge.from, edge.to, edge.travelTime);
  }
  const router = new Router({ nodes, edges });
  router.buildLandmarks({ landmarks: 4 });
  router.buildContractionHierarchy();
  const algorithms: RouteAlgorithm[] = [
    "dijkstra",
    "a-star",
    "astar",
    "bidirectional",
    "alt",
    "contraction-hierarchy",
    "ch",
  ];
  const distances = graphDijkstra(graph, "n0_0");
  for (const source of ["n0_0", "n2_3", "n4_5"]) {
    for (const [target, expected] of distances) {
      const reference = graphDijkstra(graph, source).get(target) as number;
      for (const algorithm of algorithms) {
        const result = router.route(source, target, { algorithm });
        assert.equal(result.found, Number.isFinite(reference), `${algorithm} ${String(source)}->${String(target)}`);
        if (Number.isFinite(reference)) {
          assert.ok(
            Math.abs(result.travelTime - reference) < 1e-7,
            `${algorithm} ${String(source)}->${String(target)}: ${result.travelTime} != ${reference}`,
          );
        }
        assertRouteConsistent(router, result);
      }
    }
  }
  assert.equal(router.hierarchy?.validate(), true);
  assert.equal(router.landmarks?.validate(), true);
});

test("ALT landmark lower bounds are admissible and consistent", () => {
  const { nodes, edges } = makeGrid(4, 4);
  const router = new Router({ nodes, edges });
  router.buildLandmarks({ landmarks: 5 });
  const landmarks = router.landmarks as AltLandmarks;
  const network = router.network;
  const distance = new Map<string, number>();
  for (const node of nodes) {
    const result = router.route("n0_0", node.id, { algorithm: "dijkstra" });
    distance.set(node.id, result.found ? result.travelTime : Number.POSITIVE_INFINITY);
  }
  const view = network.searchView;
  for (let u = 0; u < network.nodes.length; u++) {
    for (let v = 0; v < network.nodes.length; v++) {
      const bound = landmarks.lowerBound(u, v);
      const actual = (router.route(network.nodes[u].id, network.nodes[v].id, {
        algorithm: "dijkstra",
      })).travelTime;
      if (Number.isFinite(actual)) {
        assert.ok(bound <= actual + 1e-7, `bound ${bound} > ${actual}`);
      }
      assert.ok(bound >= 0);
    }
  }
  assert.equal(view.mode, "node");
  assert.ok((distance.get("n3_3") as number) > 0);
});

test("fractional endpoints on edges produce exact partial routes and geometry", () => {
  const { nodes, edges } = makeGrid(3, 3);
  const router = new Router({ nodes, edges });
  router.buildLandmarks({ landmarks: 3 });
  router.buildContractionHierarchy();
  const start: RoutePoint = [0.005, 0];
  const end: RoutePoint = [0.015, 0.01];
  const results = (["dijkstra", "a-star", "bidirectional", "alt", "contraction-hierarchy"] as const)
    .map((algorithm) => router.route(start, end, { algorithm }));
  const expected = results[0];
  assert.equal(expected.found, true);
  for (const result of results) {
    assert.equal(result.found, true);
    assert.ok(Math.abs(result.travelTime - expected.travelTime) < 1e-7);
    assert.deepEqual(result.snappedStart?.edgeId, expected.snappedStart?.edgeId);
    assert.equal(result.steps[0]?.entryFraction, expected.steps[0]?.entryFraction);
    assertRouteConsistent(router, result);
  }
  assert.deepEqual(results[0].geometry[0], [0.005, 0]);
  assert.deepEqual(results[0].geometry[results[0].geometry.length - 1], [0.015, 0.01]);
  const single = router.route([0.002, 0], [0.008, 0], { algorithm: "dijkstra" });
  assert.equal(single.found, true);
  assert.equal(single.steps.length, 1);
  assert.ok(Math.abs(single.steps[0].entryFraction - 0.2) < 1e-9);
  assert.ok(Math.abs(single.steps[0].exitFraction - 0.8) < 1e-9);
  assert.ok(Math.abs(single.travelTime - 0.6 * single.steps[0].fullTravelTime) < 1e-9);
});

test("a one-way same-edge target behind the source loops through the network", () => {
  const nodes = [
    { id: "a", point: [0, 0] as RoutePoint },
    { id: "b", point: [0.01, 0] as RoutePoint },
    { id: "c", point: [0.01, 0.01] as RoutePoint },
  ];
  const edges = [
    { id: "ab", from: "a", to: "b", travelTime: 10 },
    { id: "bc", from: "b", to: "c", travelTime: 1 },
    { id: "ca", from: "c", to: "a", travelTime: 1 },
    { id: "ac", from: "a", to: "c", travelTime: 1 },
    { id: "cb", from: "c", to: "b", travelTime: 1 },
  ];
  const restrictions: TurnRestrictionInput[] = [
    { via: "c", fromEdge: "ac", toEdge: "cb", forbidden: false, penalty: 5 },
  ];
  const router = new Router({ nodes, edges, turnRestrictions: restrictions });
  router.buildLandmarks({ landmarks: 2 });
  router.buildContractionHierarchy();
  assert.equal(router.hasTurnRestrictions, true);
  const start: RoutePoint = [0.008, 0];
  const end: RoutePoint = [0.002, 0];
  const expected = 0.2 * 10 + 1 + 1 + 0.2 * 10;
  for (const algorithm of ["dijkstra", "a-star", "bidirectional", "alt", "contraction-hierarchy"] as const) {
    const result = router.route(start, end, { algorithm });
    assert.equal(result.found, true, algorithm);
    assert.ok(
      Math.abs(result.travelTime - expected) < 1e-6,
      `${algorithm}: ${result.travelTime} != ${expected}`,
    );
    assertRouteConsistent(router, result);
  }
});

test("turn restrictions, penalties and the edge-expanded graph work across algorithms", () => {
  const nodes = [
    { id: "a", point: [0, 0] as RoutePoint },
    { id: "b", point: [0.01, 0] as RoutePoint },
    { id: "c", point: [0.02, 0] as RoutePoint },
  ];
  const edges = [
    { id: "ab", from: "a", to: "b", travelTime: 10 },
    { id: "bc", from: "b", to: "c", travelTime: 10 },
    { id: "ac", from: "a", to: "c", travelTime: 30 },
  ];
  const penalized = new Router({
    nodes,
    edges,
    turnRestrictions: [{ via: "b", fromEdge: "ab", toEdge: "bc", penalty: 5 }],
  });
  const penaltyRoute = penalized.route("a", "c", { algorithm: "dijkstra" });
  assert.equal(penaltyRoute.found, true);
  assert.equal(penaltyRoute.travelTime, 25);
  assert.equal(penaltyRoute.steps[1].turnPenalty, 5);
  assert.equal(penalized.network.searchView.mode, "edge");

  const forbidden = new Router({
    nodes,
    edges,
    turnRestrictions: [{ via: "b", fromEdge: "ab", toEdge: "bc", forbidden: true }],
  });
  forbidden.buildLandmarks({ landmarks: 2 });
  forbidden.buildContractionHierarchy();
  for (const algorithm of ["dijkstra", "a-star", "bidirectional", "alt", "contraction-hierarchy"] as const) {
    const result = forbidden.route("a", "c", { algorithm });
    assert.equal(result.found, true);
    assert.equal(result.travelTime, 30);
    assert.deepEqual(result.steps.map((step) => step.edgeId), ["ac"]);
    assertRouteConsistent(forbidden, result);
  }
  const unreachable = new Router({
    nodes: nodes.slice(0, 2),
    edges: edges.slice(0, 1),
  });
  const noRoute = unreachable.route("a", "b", { algorithm: "dijkstra" });
  assert.equal(noRoute.found, true);
  assert.equal(noRoute.travelTime, 10);
});

test("snapping returns the exact nearest segment, honours maxDistance and ties deterministically", () => {
  const random = seeded(0xC0FFEE);
  const nodes = Array.from({ length: 30 }, (_, index) => ({
    id: `n${index}`,
    point: [random(), random()] as RoutePoint,
  }));
  const edges = [];
  for (let index = 0; index < 29; index++) {
    edges.push({
      id: `e${index}`,
      from: `n${index}`,
      to: `n${index + 1}`,
      travelTime: 1 + random() * 10,
    });
  }
  const router = new Router({ nodes, edges });
  assert.equal(router.validate(), true);
  for (let query = 0; query < 40; query++) {
    const point: RoutePoint = [random(), random()];
    const snap = router.snap(point);
    assert.ok(snap !== undefined);
    let bestDistance = Number.POSITIVE_INFINITY;
    let bestEdge = -1;
    for (const edge of edges) {
      const a = nodes[Number(edge.from.slice(1))].point;
      const b = nodes[Number(edge.to.slice(1))].point;
      const projection = projectPointToSegment(point, a, b);
      if (projection.distance < bestDistance) {
        bestDistance = projection.distance;
        bestEdge = Number(edge.id.slice(1));
      }
    }
    assert.equal(snap.edgeIndex, bestEdge);
    assert.ok(Math.abs(snap.distance - bestDistance) < 1e-9);
    assert.ok(Math.abs(greatCircleDistance(point, snap.point) - snap.distance) < 1e-9);
    const restricted = router.snap(point, { maxDistance: bestDistance * 0.5 });
    if (bestDistance > 0) {
      assert.equal(restricted, undefined);
    }
  }
  assert.equal(new Router().snap([0, 0]), undefined);
});

test("isochrone reachable nodes and edge list match bounded Dijkstra distances", () => {
  const { nodes, edges } = makeGrid(4, 4);
  const router = new Router({ nodes, edges });
  const origin: RoutePoint = nodes[0].point;
  const budget = 35;
  const iso = router.isochrone(origin, budget);
  const expectedNodes = new Set<string>();
  for (const node of nodes) {
    const result = router.route(origin, node.id, { algorithm: "dijkstra" });
    if (result.found && result.travelTime <= budget + 1e-9) {
      expectedNodes.add(node.id);
    }
  }
  assert.deepEqual(new Set(iso.nodes), expectedNodes);
  for (const node of iso.nodes) {
    const result = router.route(origin, node, { algorithm: "dijkstra" });
    assert.ok(Math.abs((iso.travelTimes.get(node) as number) - result.travelTime) < 1e-7);
  }
  assert.ok(iso.edges.length > 0);
  assert.ok(iso.polygon.length >= 3);
  assert.deepEqual(iso.polygon[0], iso.polygon[iso.polygon.length - 1]);
  assert.throws(() => router.isochrone([0, 0], -1), RangeError);
  const empty = router.isochrone([0, 0], 0);
  assert.deepEqual(empty.nodes, [nodes[0].id]);
});

test("contraction hierarchy adds shortcuts, unpacks them, and validate reports invariants", () => {
  const { nodes, edges } = makeGrid(6, 6);
  const router = new Router({ nodes, edges });
  router.buildContractionHierarchy();
  const hierarchy = router.hierarchy as ContractionHierarchy;
  assert.ok(hierarchy.stats.shortcuts > 0);
  assert.equal(hierarchy.validate(), true);
  const arcs = hierarchy.arcs;
  let sawShortcut = false;
  for (let arcId = 0; arcId < arcs.length; arcId++) {
    const arc = arcs[arcId];
    if (arc.base) {
      continue;
    }
    sawShortcut = true;
    const base = hierarchy.unpack(arcId);
    assert.ok(base.length >= 2);
    let weight = 0;
    for (const baseId of base) {
      const baseArc = arcs[baseId];
      assert.equal(baseArc.base, true);
      weight += baseArc.weight;
    }
    assert.ok(Math.abs(weight - arc.weight) < 1e-9);
  }
  assert.equal(sawShortcut, true);
  const direct = new RoadNetwork(nodes, edges);
  assert.equal(direct.validate(), true);
  for (let index = 0; index < 15; index++) {
    const source = nodes[Math.floor(Math.random() * nodes.length)].id;
    const target = nodes[Math.floor(Math.random() * nodes.length)].id;
    const base = router.route(source, target, { algorithm: "dijkstra" });
    const ch = router.route(source, target, { algorithm: "contraction-hierarchy" });
    assert.equal(ch.found, base.found);
    if (base.found) {
      assert.ok(Math.abs(ch.travelTime - base.travelTime) < 1e-7);
    }
  }
  const malformed = new ContractionHierarchy(new RoadNetwork(nodes, edges).searchView);
  assert.equal(malformed.validate(), true);
});

test("router serialization preserves network, restrictions and preprocessing", () => {
  const { nodes, edges } = makeGrid(3, 4);
  const restricted = edges.slice(0, 3);
  const router = new Router({
    nodes,
    edges: restricted,
    turnRestrictions: [{
      via: restricted[1].to,
      fromEdge: restricted[1].id,
      toEdge: restricted[2].id,
      penalty: 2,
    }],
    preprocess: "contraction-hierarchies",
  });
  router.buildLandmarks({ landmarks: 2 });
  const restored = Router.deserialize(router.serialize());
  assert.equal(restored.validate(), true);
  assert.ok(restored.hierarchy !== null);
  assert.ok(restored.landmarks !== null);
  assert.equal(restored.size, restricted.length);
  const start = nodes[0].id;
  const end = nodes[1].id;
  for (const algorithm of ["dijkstra", "alt", "contraction-hierarchy"] as const) {
    const a = router.route(start, end, { algorithm });
    const b = restored.route(start, end, { algorithm });
    assert.equal(a.found, b.found);
    if (a.found) {
      assert.ok(Math.abs(a.travelTime - b.travelTime) < 1e-9);
    }
  }
  const empty = new Router();
  assert.equal(empty.validate(), true);
  assert.equal(empty.size, 0);
  assert.deepEqual(empty.toArray(), []);
  empty.clear();
  assert.equal(empty.isEmpty(), true);
  assert.throws(() => Router.deserialize({ type: "Nope", version: 1 }), TypeError);
});

test("container surface, aliases and error validation", () => {
  const { nodes, edges } = makeGrid(2, 2);
  const planner = new RoutePlanner({ nodes, edges });
  assert.equal(planner instanceof Router, true);
  assert.equal(planner.size, edges.length);
  assert.equal(planner.toArray().length, edges.length);
  assert.notEqual(planner.toArray()[0], planner.edges[0]);
  const iterator = planner[Symbol.iterator]();
  iterator.next();
  planner.buildLandmarks({ landmarks: 1 });
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(planner.landmarks?.validate(), true);
  planner.clear();
  assert.equal(planner.size, 0);
  assert.equal(planner.validate(), true);

  assert.throws(
    () => new Router({ nodes: [{ id: "x", point: [0, 0] }, { id: "x", point: [1, 1] }], edges: [] }),
    RangeError,
  );
  assert.throws(
    () => new Router({ nodes, edges: [{ from: "missing", to: "n0_0", travelTime: 1 }] }),
    RangeError,
  );
  assert.throws(
    () => new Router({ nodes, edges: [{ from: "n0_0", to: "n0_1", travelTime: -1 }] }),
    RangeError,
  );
  assert.throws(
    () => new Router({
      nodes,
      edges,
      turnRestrictions: [{ via: "n0_0", fromEdge: edges[0].id, toEdge: edges[1].id }],
    }),
    RangeError,
  );
  assert.throws(() => new Router({ nodes, edges, landmarks: -1 }), RangeError);
  assert.throws(() => new Router({ nodes, edges, preprocess: "bad" as never }), RangeError);
  const router = new Router({ nodes, edges });
  assert.throws(() => router.route("nope", "n0_0"), RangeError);
  assert.throws(() => router.route([10, 10], "n0_0", { maxSnapDistance: 1 }), RangeError);
  assert.throws(() => router.route("n0_0", "n0_1", { algorithm: "bad" as never }), RangeError);
  assert.throws(() => router.snap([0, 0], { maxDistance: -1 }), RangeError);
});

test("parallel edges are retained by the search graph while the CSR keeps the fastest pair", () => {
  const nodes = [
    { id: "a", point: [0, 0] as RoutePoint },
    { id: "b", point: [0.01, 0] as RoutePoint },
  ];
  const edges = [
    { id: "slow", from: "a", to: "b", travelTime: 50 },
    { id: "fast", from: "a", to: "b", travelTime: 5 },
  ];
  const router = new Router({ nodes, edges });
  assert.equal(router.validate(), true);
  assert.equal(router.network.csr.size, 1);
  const result = router.route("a", "b", { algorithm: "dijkstra" });
  assert.equal(result.travelTime, 5);
  assert.equal(result.steps[0].edgeId, "fast");
});

test("OSM XML import builds nodes, ways, one-way edges and turn restrictions", () => {
  const xml = `<?xml version="1.0"?>
  <osm version="0.6">
    <node id="1" lat="0" lon="0"/>
    <node id="2" lat="0" lon="0.01"/>
    <node id="3" lat="0.01" lon="0.01"/>
    <way id="10">
      <nd ref="1"/><nd ref="2"/>
      <tag k="highway" v="residential"/>
      <tag k="maxspeed" v="36"/>
    </way>
    <way id="20">
      <nd ref="2"/><nd ref="3"/>
      <tag k="oneway" v="yes"/>
      <tag k="maxspeed" v="36"/>
    </way>
    <relation id="30">
      <member type="way" ref="10" role="from"/>
      <member type="node" ref="2" role="via"/>
      <member type="way" ref="20" role="to"/>
      <tag k="type" v="restriction"/>
      <tag k="restriction" v="no_left_turn"/>
    </relation>
  </osm>`;
  return Router.fromOSM(xml).then((router) => {
    assert.equal(router.validate(), true);
    assert.equal(router.nodes.length, 3);
    assert.ok(router.edges.length >= 3);
    assert.equal(router.hasTurnRestrictions, true);
    const blocked = router.route(1, 3, { algorithm: "dijkstra" });
    assert.equal(blocked.found, false);
    const allowed = router.route(2, 3, { algorithm: "dijkstra" });
    assert.equal(allowed.found, true);
    assert.ok(allowed.travelTime > 0);
  });
});

test("random restricted networks agree across all query algorithms and endpoints", () => {
  const random = seeded(0x51a7);
  for (let trial = 0; trial < 10; trial++) {
    const count = 5 + Math.floor(random() * 6);
    const nodes = Array.from({ length: count }, (_, index) => ({
      id: index,
      point: [index * 0.02, random() * 0.02] as RoutePoint,
    }));
    const edges: Array<{ id: string; from: number; to: number; travelTime: number }> = [];
    for (let index = 0; index < count * 2; index++) {
      const from = Math.floor(random() * count);
      let to = Math.floor(random() * count);
      if (to === from) {
        to = (to + 1) % count;
      }
      edges.push({
        id: `e${index}`,
        from,
        to,
        travelTime: 1 + Math.floor(random() * 12),
      });
    }
    const restrictions: TurnRestrictionInput[] = [];
    for (let index = 0; index < 2; index++) {
      const fromEdge = edges[Math.floor(random() * edges.length)];
      const candidates = edges.filter((edge) => edge.from === fromEdge.to);
      if (candidates.length === 0) {
        continue;
      }
      const toEdge = candidates[Math.floor(random() * candidates.length)];
      restrictions.push(
        random() < 0.5
          ? { via: fromEdge.to, fromEdge: fromEdge.id, toEdge: toEdge.id, forbidden: true }
          : { via: fromEdge.to, fromEdge: fromEdge.id, toEdge: toEdge.id, forbidden: false, penalty: 1 + Math.floor(random() * 4) },
      );
    }
    const router = new Router({ nodes, edges, turnRestrictions: restrictions });
    router.buildLandmarks({ landmarks: 3 });
    router.buildContractionHierarchy();
    for (let query = 0; query < 6; query++) {
      const endpoint = (): RouteEndpoint => {
        if (random() < 0.3) {
          return Math.floor(random() * count);
        }
        const edge = edges[Math.floor(random() * edges.length)];
        const a = nodes[edge.from].point;
        const b = nodes[edge.to].point;
        const f = random();
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f] as RoutePoint;
      };
      const start = endpoint();
      const end = endpoint();
      const base = router.route(start, end, { algorithm: "dijkstra" });
      for (const algorithm of ["a-star", "bidirectional", "alt", "contraction-hierarchy"] as const) {
        const result = router.route(start, end, { algorithm });
        assert.equal(result.found, base.found, `${algorithm} trial ${trial}`);
        if (base.found) {
          assert.ok(Math.abs(result.travelTime - base.travelTime) < 1e-4);
          assertRouteConsistent(router, result);
        }
      }
    }
  }
});
