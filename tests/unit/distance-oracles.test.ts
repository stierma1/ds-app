import test from "node:test";
import assert from "node:assert/strict";

import {
  AdjacencyList,
  dijkstra,
  gridGraph,
  pathGraph,
  randomGraph,
} from "../../src/graphs/index.ts";
import type { Graph, Vertex } from "../../src/graphs/index.ts";
import {
  buildSpanner,
  landmarkOracle,
  ThorupZwickOracle,
} from "../../src/distance-oracles/index.ts";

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

function randomConnectedGraph(
  order: number,
  extraProbability: number,
  seed: number,
): Graph {
  const random = seeded(seed);
  const graph = new AdjacencyList(false);
  for (let vertex = 0; vertex < order; vertex++) {
    graph.addVertex(vertex);
  }
  for (let vertex = 0; vertex + 1 < order; vertex++) {
    graph.addEdge(vertex, vertex + 1, randomInt(random, 1, 10));
  }
  for (let from = 0; from < order; from++) {
    for (let to = from + 2; to < order; to++) {
      if (random() < extraProbability) {
        graph.addEdge(from, to, randomInt(random, 1, 20));
      }
    }
  }
  return graph;
}

function allPairs(graph: Graph): Map<Vertex, Map<Vertex, number>> {
  const result = new Map<Vertex, Map<Vertex, number>>();
  for (const vertex of graph.vertices()) {
    result.set(vertex, dijkstra(graph, vertex));
  }
  return result;
}

function pathWeight(graph: Graph, walk: readonly Vertex[]): number {
  let total = 0;
  for (let i = 0; i + 1 < walk.length; i++) {
    const edge = graph.getEdge(walk[i], walk[i + 1]);
    assert.ok(edge, `walk uses a missing edge ${String(walk[i])}-${String(walk[i + 1])}`);
    total += edge.weight;
  }
  return total;
}

function assertClose(actual: number, expected: number, message: string): void {
  const scale = Math.max(1, Math.abs(actual), Math.abs(expected));
  assert.ok(
    Math.abs(actual - expected) <= 1e-9 * scale,
    `${message}: ${actual} vs ${expected}`,
  );
}

test("Thorup-Zwick satisfies the 2k-1 stretch bound", () => {
  for (const k of [1, 2, 3, 4]) {
    const graph = randomConnectedGraph(32, 0.2, 100 + k);
    const oracle = new ThorupZwickOracle(graph, { k, rng: 7 + k });
    assert.equal(oracle.order, 32);
    assert.equal(oracle.stretch, 2 * k - 1);
    const exact = allPairs(graph);
    for (let u = 0; u < 32; u++) {
      for (let v = u + 1; v < 32; v++) {
        const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
        const estimate = oracle.distance(u, v);
        if (truth === Number.POSITIVE_INFINITY) {
          assert.equal(estimate, Number.POSITIVE_INFINITY);
          continue;
        }
        assert.ok(estimate >= truth - 1e-9, `k=${k} ${u}-${v} below exact`);
        assert.ok(
          estimate <= (2 * k - 1) * truth + 1e-9,
          `k=${k} ${u}-${v}: ${estimate} exceeds stretch of ${truth}`,
        );
      }
    }
    assert.equal(oracle.validate(), true);
  }
});

test("Thorup-Zwick is exact for k = 1", () => {
  const graph = randomConnectedGraph(24, 0.3, 11);
  const oracle = new ThorupZwickOracle(graph, { k: 1, rng: 1 });
  const exact = allPairs(graph);
  for (let u = 0; u < 24; u++) {
    for (let v = 0; v < 24; v++) {
      assertClose(
        oracle.distance(u, v),
        (exact.get(u) as Map<Vertex, number>).get(v) as number,
        `k=1 pair ${u}-${v}`,
      );
    }
  }
  assert.equal(oracle.spaceEstimate, 24 * 24);
});

test("Thorup-Zwick handles paths, grids, trees, and disconnected graphs", () => {
  const cases: Array<{ name: string; graph: Graph }> = [
    {
      name: "path",
      graph: pathGraph(20, { weight: (from) => (from % 3) + 1 }),
    },
    {
      name: "grid",
      graph: gridGraph(5, 5, {
        weight: (from, to) => ((from * 7 + to * 3) % 5) + 1,
      }),
    },
  ];
  for (const { name, graph } of cases) {
    for (const k of [2, 3]) {
      const oracle = new ThorupZwickOracle(graph, { k, rng: 3 });
      const exact = allPairs(graph);
      for (const u of graph.vertices()) {
        for (const v of graph.vertices()) {
          const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
          const estimate = oracle.distance(u, v);
          assert.ok(estimate >= truth - 1e-9, `${name} k=${k}`);
          assert.ok(
            estimate <= (2 * k - 1) * truth + 1e-9,
            `${name} k=${k} ${String(u)}-${String(v)}`,
          );
        }
      }
      assert.equal(oracle.validate(), true);
    }
  }

  const split = new AdjacencyList(false);
  split.addEdge(0, 1, 2);
  split.addEdge(1, 2, 3);
  split.addEdge(10, 11, 4);
  const oracle = new ThorupZwickOracle(split, { k: 3, rng: 9 });
  assert.equal(oracle.distance(0, 11), Number.POSITIVE_INFINITY);
  assert.deepEqual(oracle.path(0, 11), []);
  assert.equal(oracle.validate(), true);
});

test("Thorup-Zwick path is a walk of the returned length", () => {
  const graph = randomConnectedGraph(28, 0.18, 5);
  for (const k of [2, 3]) {
    const oracle = new ThorupZwickOracle(graph, { k, rng: 21 + k });
    for (let u = 0; u < 28; u += 3) {
      for (let v = 0; v < 28; v += 5) {
        if (u === v) {
          assert.deepEqual(oracle.path(u, v), [u]);
          continue;
        }
        const walk = oracle.path(u, v);
        assert.ok(walk.length > 0);
        assert.equal(walk[0], u);
        assert.equal(walk[walk.length - 1], v);
        assertClose(
          pathWeight(graph, walk),
          oracle.distance(u, v),
          `path weight k=${k} ${u}-${v}`,
        );
      }
    }
  }
});

test("Thorup-Zwick space grows with 1 + 1/k and validate detects corruption", () => {
  const graph = randomConnectedGraph(64, 0.1, 17);
  const spaces: number[] = [];
  for (const k of [1, 2, 3, 4]) {
    const oracle = new ThorupZwickOracle(graph, { k, rng: 31 });
    spaces.push(oracle.spaceEstimate);
    assert.ok(oracle.spaceEstimate >= 64);
  }
  assert.equal(spaces[0], 64 * 64);
  assert.ok(spaces[1] < spaces[0]);
  assert.ok(spaces[3] <= spaces[1]);

  const oracle = new ThorupZwickOracle(graph, { k: 3, rng: 31 });
  assert.equal(oracle.validate(), true);
  const internals = oracle as unknown as {
    _bunches: Array<Map<number, number>>;
  };
  internals._bunches[0].set(1, 1_000_000);
  const verdict = oracle.validate();
  assert.notEqual(verdict, true);
  assert.equal(typeof verdict, "string");
});

test("Thorup-Zwick is reproducible for a fixed seed", () => {
  const graph = randomConnectedGraph(40, 0.15, 23);
  const first = new ThorupZwickOracle(graph, { k: 3, rng: 99 });
  const second = new ThorupZwickOracle(graph, { k: 3, rng: 99 });
  assert.equal(first.spaceEstimate, second.spaceEstimate);
  for (let u = 0; u < 40; u += 4) {
    for (let v = 0; v < 40; v += 7) {
      assert.equal(first.distance(u, v), second.distance(u, v));
    }
  }
});

test("distance oracles reject invalid graphs, parameters, and vertices", () => {
  const directed = new AdjacencyList(true);
  directed.addEdge("a", "b", 1);
  assert.throws(() => new ThorupZwickOracle(directed, { k: 2 }), RangeError);
  assert.throws(() => landmarkOracle(directed, ["a"]), RangeError);
  assert.throws(() => buildSpanner(directed, 2), RangeError);

  const negative = new AdjacencyList(false);
  negative.addEdge("a", "b", -1);
  assert.throws(() => new ThorupZwickOracle(negative, { k: 2 }), RangeError);
  assert.throws(() => landmarkOracle(negative, ["a"]), RangeError);
  assert.throws(() => buildSpanner(negative, 2), RangeError);

  const graph = randomConnectedGraph(6, 0.4, 2);
  assert.throws(() => new ThorupZwickOracle(graph, { k: 0 }), RangeError);
  assert.throws(() => new ThorupZwickOracle(graph, { k: 1.5 }), RangeError);
  assert.throws(() => buildSpanner(graph, 0), RangeError);
  assert.throws(
    () => buildSpanner(graph, 2, { algorithm: "bogus" as "greedy" }),
    RangeError,
  );
  const oracle = new ThorupZwickOracle(graph, { k: 2, rng: 1 });
  assert.throws(() => oracle.distance(100, 0), RangeError);
  assert.throws(() => oracle.path(0, 100), RangeError);
  assert.throws(() => landmarkOracle(graph, [100]), RangeError);
});

test("landmark oracle returns triangle-inequality upper bounds", () => {
  const graph = randomConnectedGraph(30, 0.2, 41);
  const oracle = landmarkOracle(graph, [0, 10, 20]);
  assert.equal(oracle.order, 30);
  assert.equal(oracle.stretch, Number.POSITIVE_INFINITY);
  assert.equal(oracle.spaceEstimate, 3 * 30);
  const exact = allPairs(graph);
  for (let u = 0; u < 30; u += 2) {
    for (let v = 0; v < 30; v += 3) {
      const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
      const estimate = oracle.distance(u, v);
      if (u === v) {
        assert.equal(estimate, 0);
        continue;
      }
      assert.ok(estimate >= truth - 1e-9);
      if (u === 0 || u === 10 || u === 20 || v === 0 || v === 10 || v === 20) {
        assertClose(estimate, truth, `landmark pair ${u}-${v}`);
      }
      const walk = oracle.path(u, v);
      assert.equal(walk[0], u);
      assert.equal(walk[walk.length - 1], v);
      assertClose(pathWeight(graph, walk), estimate, `landmark path ${u}-${v}`);
    }
  }
  assert.equal(oracle.validate(), true);
});

test("landmark oracle handles empty landmarks and duplicates", () => {
  const graph = randomConnectedGraph(8, 0.5, 3);
  const empty = landmarkOracle(graph, []);
  assert.equal(empty.distance(0, 1), Number.POSITIVE_INFINITY);
  assert.deepEqual(empty.path(0, 1), []);
  assert.equal(empty.validate(), true);

  const duplicate = landmarkOracle(graph, [2, 2, 5]);
  assert.equal(duplicate.spaceEstimate, 2 * 8);
  assert.equal(duplicate.validate(), true);
});

test("greedy spanner preserves 2k-1 stretch", () => {
  for (const k of [2, 3, 4]) {
    const graph = randomConnectedGraph(22, 0.3, 50 + k);
    const edges = buildSpanner(graph, k, { algorithm: "greedy" });
    assert.ok(edges.length <= graph.size);
    const spanner = new AdjacencyList(false);
    for (const vertex of graph.vertices()) {
      spanner.addVertex(vertex);
    }
    for (const edge of edges) {
      spanner.addEdge(edge.from, edge.to, edge.weight);
    }
    const exact = allPairs(graph);
    const approximate = allPairs(spanner);
    for (const u of graph.vertices()) {
      for (const v of graph.vertices()) {
        const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
        const actual = (approximate.get(u) as Map<Vertex, number>).get(v) as number;
        assert.ok(actual >= truth - 1e-9);
        assert.ok(
          actual <= (2 * k - 1) * truth + 1e-9,
          `greedy k=${k} ${String(u)}-${String(v)}: ${actual} vs ${truth}`,
        );
      }
    }
  }
});

test("Baswana-Sen spanner preserves 2k-1 stretch", () => {
  for (const k of [2, 3, 4]) {
    const graph = randomConnectedGraph(28, 0.2, 80 + k);
    const edges = buildSpanner(graph, k, { algorithm: "baswana-sen", rng: 5 });
    assert.ok(edges.length <= graph.size);
    const spanner = new AdjacencyList(false);
    for (const vertex of graph.vertices()) {
      spanner.addVertex(vertex);
    }
    for (const edge of edges) {
      spanner.addEdge(edge.from, edge.to, edge.weight);
    }
    const exact = allPairs(graph);
    const approximate = allPairs(spanner);
    for (const u of graph.vertices()) {
      for (const v of graph.vertices()) {
        const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
        const actual = (approximate.get(u) as Map<Vertex, number>).get(v) as number;
        assert.ok(actual >= truth - 1e-9);
        assert.ok(
          actual <= (2 * k - 1) * truth + 1e-9,
          `baswana-sen k=${k} ${String(u)}-${String(v)}: ${actual} vs ${truth}`,
        );
      }
    }
  }
});

test("spanners are reproducible and k = 1 keeps every edge", () => {
  const graph = randomConnectedGraph(20, 0.25, 67);
  const first = buildSpanner(graph, 3, { algorithm: "baswana-sen", rng: 42 });
  const second = buildSpanner(graph, 3, { algorithm: "baswana-sen", rng: 42 });
  assert.deepEqual(
    first.map((edge) => `${String(edge.from)}-${String(edge.to)}`),
    second.map((edge) => `${String(edge.from)}-${String(edge.to)}`),
  );
  assert.equal(buildSpanner(graph, 1, { algorithm: "greedy" }).length, graph.size);
  assert.equal(
    buildSpanner(graph, 1, { algorithm: "baswana-sen" }).length,
    graph.size,
  );
});

test("randomGraph with fixed rng is handled", () => {
  const graph = randomGraph(24, 0.2, {
    weight: (from, to) => ((from + to) % 7) + 1,
    random: seeded(13),
  });
  for (const k of [2, 3]) {
    const oracle = new ThorupZwickOracle(graph, { k, rng: 8 });
    const exact = allPairs(graph);
    for (let u = 0; u < 24; u++) {
      for (let v = u + 1; v < 24; v++) {
        const truth = (exact.get(u) as Map<Vertex, number>).get(v) as number;
        const estimate = oracle.distance(u, v);
        if (truth === Number.POSITIVE_INFINITY) {
          assert.equal(estimate, Number.POSITIVE_INFINITY);
        } else {
          assert.ok(estimate >= truth - 1e-9);
          assert.ok(estimate <= (2 * k - 1) * truth + 1e-9);
        }
      }
    }
    assert.equal(oracle.validate(), true);
  }
});

/** Minimal undirected graph view that allows parallel edges and self-loops. */
function rawGraph(
  order: number,
  edges: Array<{ from: number; to: number; weight: number }>,
): Graph {
  return {
    directed: false,
    order,
    size: edges.length,
    vertices: () => Array.from({ length: order }, (_, index) => index),
    edges: () => edges,
  } as unknown as Graph;
}

test("BUG: Thorup-Zwick with k >= 2 accepts the empty graph", () => {
  for (const k of [2, 3, 4]) {
    const oracle = new ThorupZwickOracle(rawGraph(0, []), { k, rng: 1 });
    assert.equal(oracle.order, 0);
    assert.equal(oracle.spaceEstimate, 0);
    assert.equal(oracle.validate(), true);
  }
});

test("BUG: greedy spanner keeps a huge-weight bridge when (2k-1) w overflows", () => {
  const graph = rawGraph(3, [
    { from: 0, to: 1, weight: 1e308 },
    { from: 1, to: 2, weight: 1 },
  ]);
  for (const algorithm of ["greedy", "baswana-sen"] as const) {
    for (const k of [2, 3]) {
      const spanner = buildSpanner(graph, k, { algorithm, rng: 3 });
      assert.equal(spanner.length, 2, `${algorithm} k=${k}`);
    }
  }
});

test("BUG: Thorup-Zwick build has no hidden O(n^2) work on many small components", () => {
  // 20000 two-vertex components: every component is forced a level-1 center,
  // so a full-array Dijkstra per center costs Θ(n²) while cluster-pruned
  // growth costs O(n + m).
  const pairs = 20_000;
  const edges: Array<{ from: number; to: number; weight: number }> = [];
  for (let i = 0; i < pairs; i++) {
    edges.push({ from: 2 * i, to: 2 * i + 1, weight: 1 });
  }
  const start = performance.now();
  const oracle = new ThorupZwickOracle(rawGraph(2 * pairs, edges), { k: 2, rng: 1 });
  const elapsed = performance.now() - start;
  assert.ok(elapsed < 1500, `build took ${elapsed.toFixed(0)} ms`);
  assert.equal(oracle.distance(0, 1), 1);
  assert.equal(oracle.distance(0, 2), Number.POSITIVE_INFINITY);
});

test("BUG: Thorup-Zwick validate detects a missing bunch entry", () => {
  const graph = randomConnectedGraph(40, 0.15, 5);
  const oracle = new ThorupZwickOracle(graph, { k: 3, rng: 11 });
  assert.equal(oracle.validate(), true);
  const internals = oracle as unknown as { _bunches: Array<Map<number, number>> };
  const bunch = internals._bunches[7];
  const [first] = bunch.keys();
  bunch.delete(first);
  assert.equal(typeof oracle.validate(), "string");
});

test("Thorup-Zwick treats overflowing path sums as unreachable and stays valid", () => {
  const graph = rawGraph(3, [
    { from: 0, to: 1, weight: 1e308 },
    { from: 1, to: 2, weight: 1e308 },
  ]);
  for (const k of [1, 2, 3]) {
    const oracle = new ThorupZwickOracle(graph, { k, rng: 2 });
    assert.equal(oracle.validate(), true);
    if (k === 1) {
      assert.equal(oracle.distance(0, 1), 1e308);
    }
    // d(0, 2) itself overflows; estimates through a far center may overflow
    // as well (see the module README's floating-point note).
    assert.equal(oracle.distance(0, 2), Number.POSITIVE_INFINITY);
    assert.deepEqual(oracle.path(0, 2), []);
  }
});
