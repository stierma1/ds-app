import test from "node:test";
import assert from "node:assert/strict";

import {
  DecrementalForestConnectivity,
  DynamicAPSP,
  DynamicConnectivity,
  DynamicMSF,
  FredericksonMSF,
  IncrementalConnectivity,
  IncrementalSSSP,
  UnsupportedError,
} from "../../src/index.ts";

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

interface ModelEdge {
  from: number;
  to: number;
  weight: number;
  active: boolean;
}

class GraphModel {
  readonly vertices: number[];
  readonly edges: ModelEdge[] = [];

  constructor(count: number) {
    this.vertices = Array.from({ length: count }, (_, index) => index);
  }

  addEdge(from: number, to: number, weight = 1): void {
    this.edges.push({ from, to, weight, active: true });
  }

  removeEdge(from: number, to: number): boolean {
    for (let index = this.edges.length - 1; index >= 0; index--) {
      const edge = this.edges[index];
      if (
        edge.active &&
        ((edge.from === from && edge.to === to) ||
          (edge.from === to && edge.to === from))
      ) {
        edge.active = false;
        return true;
      }
    }
    return false;
  }

  get size(): number {
    return this.edges.filter((edge) => edge.active).length;
  }

  adjacency(): Map<number, Array<[number, number]>> {
    const result = new Map<number, Array<[number, number]>>();
    for (const vertex of this.vertices) {
      result.set(vertex, []);
    }
    for (const edge of this.edges) {
      if (!edge.active) {
        continue;
      }
      (result.get(edge.from) as Array<[number, number]>).push([
        edge.to,
        edge.weight,
      ]);
      (result.get(edge.to) as Array<[number, number]>).push([
        edge.from,
        edge.weight,
      ]);
    }
    return result;
  }

  components(): number[][] {
    const adjacency = this.adjacency();
    const seen = new Set<number>();
    const groups: number[][] = [];
    for (const start of this.vertices) {
      if (seen.has(start)) {
        continue;
      }
      const group: number[] = [];
      const stack = [start];
      seen.add(start);
      while (stack.length !== 0) {
        const vertex = stack.pop() as number;
        group.push(vertex);
        for (const [next] of adjacency.get(vertex) as Array<[number, number]>) {
          if (!seen.has(next)) {
            seen.add(next);
            stack.push(next);
          }
        }
      }
      groups.push(group.sort((left, right) => left - right));
    }
    return groups;
  }

  componentOf(vertex: number): number[] {
    return this.components().find((group) => group.includes(vertex)) as number[];
  }

  mstWeight(): number {
    const parent = new Map<number, number>();
    const find = (value: number): number => {
      let root = value;
      while ((parent.get(root) as number) !== root) {
        root = parent.get(root) as number;
      }
      while ((parent.get(value) as number) !== value) {
        const next = parent.get(value) as number;
        parent.set(value, root);
        value = next;
      }
      return root;
    };
    for (const vertex of this.vertices) {
      parent.set(vertex, vertex);
    }
    const edges = this.edges
      .filter((edge) => edge.active)
      .slice()
      .sort((left, right) => left.weight - right.weight);
    let total = 0;
    for (const edge of edges) {
      const left = find(edge.from);
      const right = find(edge.to);
      if (left !== right) {
        parent.set(left, right);
        total += edge.weight;
      }
    }
    return total;
  }

  floydWarshall(): number[][] {
    const count = this.vertices.length;
    const distance = Array.from({ length: count }, (_, row) =>
      Array.from({ length: count }, (_, column) =>
        row === column ? 0 : Infinity,
      ),
    );
    for (const edge of this.edges) {
      if (!edge.active) {
        continue;
      }
      if (edge.weight < distance[edge.from][edge.to]) {
        distance[edge.from][edge.to] = edge.weight;
        distance[edge.to][edge.from] = edge.weight;
      }
    }
    for (let middle = 0; middle < count; middle++) {
      for (let from = 0; from < count; from++) {
        for (let to = 0; to < count; to++) {
          const candidate = distance[from][middle] + distance[middle][to];
          if (candidate < distance[from][to]) {
            distance[from][to] = candidate;
          }
        }
      }
    }
    return distance;
  }

  pathCost(path: readonly number[]): number {
    let total = 0;
    for (let index = 1; index < path.length; index++) {
      let best = Infinity;
      for (const edge of this.edges) {
        if (
          edge.active &&
          ((edge.from === path[index - 1] && edge.to === path[index]) ||
            (edge.from === path[index] && edge.to === path[index - 1]))
        ) {
          best = Math.min(best, edge.weight);
        }
      }
      total += best;
    }
    return total;
  }
}

function assertConnectivity(
  graph: {
    connected(u: number, v: number): boolean;
    componentCount: number;
    componentSize(v: number): number;
  },
  model: GraphModel,
): void {
  const groups = model.components();
  assert.equal(graph.componentCount, groups.length);
  for (const vertex of model.vertices) {
    const group = model.componentOf(vertex);
    assert.equal(graph.componentSize(vertex), group.length);
    for (const other of model.vertices) {
      assert.equal(
        graph.connected(vertex, other),
        group.includes(other),
        `connected(${vertex}, ${other})`,
      );
    }
  }
}

test("IncrementalConnectivity unions insertions and rejects deletions", () => {
  const random = seeded(0x29_0001);
  const graph = new IncrementalConnectivity();
  const model = new GraphModel(12);
  for (const vertex of model.vertices) {
    assert.equal(graph.addVertex(vertex), true);
    assert.equal(graph.addVertex(vertex), false);
  }
  for (let step = 0; step < 300; step++) {
    const from = randomInt(random, 0, model.vertices.length - 1);
    const to = randomInt(random, 0, model.vertices.length - 1);
    if (from === to) {
      assert.equal(graph.addEdge(from, to), false);
      continue;
    }
    assert.equal(graph.addEdge(from, to, randomInt(random, 1, 9)), true);
    model.addEdge(from, to);
    assertConnectivity(graph, model);
    if (step % 37 === 0) {
      assert.equal(graph.validate(), true);
    }
  }
  assert.equal(graph.size, model.size);
  assert.throws(() => graph.removeEdge(0, 1), UnsupportedError);

  const seededGraph = new IncrementalConnectivity({
    vertices: ["a", "b", "c"],
    edges: [["a", "b"], ["b", "c", 3]],
  });
  assert.equal(seededGraph.connected("a", "c"), true);
  assert.equal(seededGraph.componentCount, 1);
  assert.equal(seededGraph.validate(), true);
});

test("DecrementalForestConnectivity deletes every edge and tracks replacement paths", () => {
  const random = seeded(0x29_0002);
  const count = 10;
  const graph = new DecrementalForestConnectivity();
  const model = new GraphModel(count);
  for (const vertex of model.vertices) {
    graph.addVertex(vertex);
  }
  for (let index = 0; index < 45; index++) {
    const from = randomInt(random, 0, count - 1);
    const to = randomInt(random, 0, count - 1);
    if (from === to) {
      continue;
    }
    graph.addEdge(from, to, randomInt(random, 1, 7));
    model.addEdge(from, to);
  }
  // Force several parallel paths so replacement search has work to do.
  graph.addEdge(0, 1, 1);
  model.addEdge(0, 1);
  graph.addEdge(0, 2, 1);
  model.addEdge(0, 2);
  graph.addEdge(2, 3, 1);
  model.addEdge(2, 3);
  graph.addEdge(1, 3, 1);
  model.addEdge(1, 3);

  assert.equal(graph.validate(), true);

  let sealed = false;
  while (model.size > 0) {
    const active = model.edges.filter((edge) => edge.active);
    const edge = active[randomInt(random, 0, active.length - 1)];
    assert.equal(graph.removeEdge(edge.from, edge.to), true);
    assert.equal(model.removeEdge(edge.from, edge.to), true);
    if (!sealed) {
      sealed = true;
      assert.equal(graph.sealed, true);
      assert.throws(() => graph.addEdge(0, 1), UnsupportedError);
    }
    assertConnectivity(graph, model);
  }
  assert.equal(graph.size, 0);
  assert.equal(graph.componentCount, count);
  assert.equal(graph.validate(), true);
});

test("DynamicConnectivity handles interleaved insertions and deletions", () => {
  const random = seeded(0x29_0003);
  const count = 9;
  const graph = new DynamicConnectivity();
  const model = new GraphModel(count);
  for (const vertex of model.vertices) {
    graph.addVertex(vertex);
  }
  for (let step = 0; step < 500; step++) {
    const choice = random();
    if (choice < 0.62 || model.size === 0) {
      const from = randomInt(random, 0, count - 1);
      const to = randomInt(random, 0, count - 1);
      if (from === to) {
        continue;
      }
      graph.addEdge(from, to, randomInt(random, 1, 9));
      model.addEdge(from, to);
    } else {
      const edge = model.edges[randomInt(random, 0, model.edges.length - 1)];
      assert.equal(graph.removeEdge(edge.from, edge.to), model.removeEdge(edge.from, edge.to));
    }
    assert.equal(graph.size, model.size);
    assertConnectivity(graph, model);
    if (step % 41 === 0) {
      assert.equal(graph.validate(), true);
    }
  }
  assert.equal(graph.validate(), true);

  const example = new DynamicConnectivity();
  example.addEdge("a", "b");
  example.addEdge("b", "c");
  example.addEdge("a", "c");
  example.removeEdge("a", "b");
  assert.equal(example.connected("a", "b"), true);
  example.removeEdge("b", "c");
  assert.equal(example.connected("a", "b"), false);
  assert.equal(example.validate(), true);
});

test("DynamicMSF matches Kruskal after every insertion and deletion", () => {
  const random = seeded(0x29_0004);
  const count = 8;
  const graph = new DynamicMSF();
  const model = new GraphModel(count);
  for (const vertex of model.vertices) {
    graph.addVertex(vertex);
  }
  for (let step = 0; step < 320; step++) {
    const choice = random();
    if (choice < 0.6 || model.size === 0) {
      const from = randomInt(random, 0, count - 1);
      const to = randomInt(random, 0, count - 1);
      if (from === to) {
        continue;
      }
      const weight = randomInt(random, 1, 20);
      graph.addEdge(from, to, weight);
      model.addEdge(from, to, weight);
    } else {
      const edge = model.edges[randomInt(random, 0, model.edges.length - 1)];
      assert.equal(
        graph.removeEdge(edge.from, edge.to),
        model.removeEdge(edge.from, edge.to),
      );
    }
    assert.equal(graph.size, model.size);
    assert.equal(graph.weight, model.mstWeight(), `weight at step ${step}`);
    const forest = [...graph.forestEdges()];
    assert.equal(forest.length, count - model.components().length);
    for (const edge of forest) {
      assert.equal(graph.inForest(edge.from, edge.to), true);
    }
    if (step % 31 === 0) {
      assert.equal(graph.validate(), true);
    }
  }
  assert.equal(graph.validate(), true);

  const alternate = new FredericksonMSF();
  alternate.addEdge("a", "b", 4);
  alternate.addEdge("b", "c", 1);
  alternate.addEdge("a", "c", 2);
  assert.equal(alternate.weight, 3);
  assert.equal(alternate.inForest("a", "c"), true);
  assert.equal(alternate.inForest("a", "b"), false);
  assert.equal(alternate.validate(), true);
});

test("IncrementalSSSP propagates relaxations and rejects negative weights", () => {
  const random = seeded(0x29_0005);
  const count = 7;
  const graph = new IncrementalSSSP();
  const model = new GraphModel(count);
  for (const vertex of model.vertices) {
    graph.addVertex(vertex);
  }
  for (let step = 0; step < 160; step++) {
    const from = randomInt(random, 0, count - 1);
    const to = randomInt(random, 0, count - 1);
    if (from === to) {
      continue;
    }
    const weight = randomInt(random, 0, 9);
    graph.addEdge(from, to, weight);
    model.addEdge(from, to, weight);
    const expected = model.floydWarshall();
    for (const start of model.vertices) {
      for (const target of model.vertices) {
        const distance = graph.distance(start, target);
        assert.equal(
          distance,
          expected[start][target],
          `distance ${start}->${target} at step ${step}`,
        );
        const path = graph.path(start, target);
        if (!Number.isFinite(distance)) {
          assert.deepEqual(path, []);
        } else {
          assert.equal(path[0], start);
          assert.equal(path[path.length - 1], target);
          assert.equal(model.pathCost(path as number[]), distance);
        }
      }
    }
    if (step % 23 === 0) {
      assert.equal(graph.validate(), true);
    }
  }
  assert.equal(graph.validate(), true);
  assert.throws(() => graph.removeEdge(0, 1), UnsupportedError);
  assert.throws(() => graph.addEdge(0, 1, -1), TypeError);

  const disconnected = new IncrementalSSSP({
    vertices: [1, 2],
  });
  assert.equal(disconnected.distance(1, 2), Infinity);
  assert.deepEqual(disconnected.path(1, 2), []);
  assert.deepEqual(disconnected.path(1, 1), [1]);
});

test("DynamicAPSP rebuilds after deletions and matches Floyd-Warshall", () => {
  const random = seeded(0x29_0006);
  const count = 6;
  const graph = new DynamicAPSP();
  const model = new GraphModel(count);
  for (const vertex of model.vertices) {
    graph.addVertex(vertex);
  }
  for (let step = 0; step < 220; step++) {
    const choice = random();
    if (choice < 0.58 || model.size === 0) {
      const from = randomInt(random, 0, count - 1);
      const to = randomInt(random, 0, count - 1);
      if (from === to) {
        continue;
      }
      const weight = randomInt(random, 1, 12);
      graph.addEdge(from, to, weight);
      model.addEdge(from, to, weight);
    } else {
      const edge = model.edges[randomInt(random, 0, model.edges.length - 1)];
      assert.equal(
        graph.removeEdge(edge.from, edge.to),
        model.removeEdge(edge.from, edge.to),
      );
    }
    const expected = model.floydWarshall();
    for (const start of model.vertices) {
      for (const target of model.vertices) {
        assert.equal(
          graph.distance(start, target),
          expected[start][target],
          `distance ${start}->${target} at step ${step}`,
        );
      }
    }
    if (step % 17 === 0) {
      assert.equal(graph.validate(), true);
    }
  }
  assert.equal(graph.validate(), true);
  assert.throws(() => graph.addEdge(0, 1, -2), TypeError);
});

// ---------------------------------------------------------------------------
// Phase 7 audit regressions
// ---------------------------------------------------------------------------

test("BUG: removeEdge(v, v) and hasEdge(v, v) must not match an arbitrary incident edge", () => {
  for (const make of [
    () => new DynamicConnectivity(),
    () => new DecrementalForestConnectivity(),
    () => new DynamicMSF(),
    () => new DynamicAPSP(),
  ]) {
    const graph = make();
    graph.addEdge(1, 2, 1);
    graph.addEdge(1, 3, 1);
    assert.equal(graph.hasEdge(1, 1), false);
    assert.equal(graph.removeEdge(1, 1), false);
    assert.equal(graph.size, 2);
    assert.equal(graph.hasEdge(1, 2), true);
    assert.equal(graph.hasEdge(1, 3), true);
    assert.equal(graph.validate(), true);
  }
  const incremental = new IncrementalSSSP();
  incremental.addEdge(1, 2, 1);
  assert.equal(incremental.hasEdge(1, 1), false);
  assert.equal(incremental.hasEdge(2, 2), false);
});

/** Counts how many vertices collectComponent walks during one call of `run`. */
function walkedVertices(graph: object, run: () => void): number {
  const target = graph as { collectComponent(start: number): number[] };
  const original = target.collectComponent;
  let walked = 0;
  target.collectComponent = function (this: unknown, start: number): number[] {
    const result = original.call(this, start);
    walked += result.length;
    return result;
  };
  try {
    run();
  } finally {
    delete (target as { collectComponent?: unknown }).collectComponent;
  }
  return walked;
}

test("BUG: tree-edge deletion walks only the smaller side of the cut (O(log n + s + e_s))", () => {
  const n = 3000;
  for (const make of [
    () => new DynamicConnectivity(),
    () => new DecrementalForestConnectivity(),
    () => new DynamicMSF(),
  ]) {
    const graph = make();
    for (let vertex = 0; vertex + 1 < n; vertex++) {
      graph.addEdge(vertex, vertex + 1, 1);
    }
    // The `from` endpoint sits on the large side; s = 1.
    const walked = walkedVertices(graph, () => {
      assert.equal(graph.removeEdge(n - 2, n - 1), true);
    });
    assert.ok(walked <= 2, `walked ${walked} vertices for a cut with s = 1`);
    assert.equal(graph.validate(), true);
  }
});

test("BUG: removeEdge(center, leaf) does not scan the high-degree endpoint", () => {
  const n = 2000;
  for (const make of [
    () => new DynamicConnectivity(),
    () => new DynamicMSF(),
    () => new DynamicAPSP(),
  ]) {
    const graph = make();
    for (let leaf = 1; leaf < n; leaf++) {
      graph.addEdge(0, leaf, 1);
    }
    const incident = (graph as unknown as { _incident: Map<number, Set<number>> })
      ._incident.get(0) as Set<number> & { [Symbol.iterator]?: unknown };
    let scans = 0;
    Object.defineProperty(incident, Symbol.iterator, {
      configurable: true,
      value: function (this: Set<number>) {
        scans++;
        return Set.prototype[Symbol.iterator].call(this);
      },
    });
    assert.equal(graph.hasEdge(0, n - 1), true);
    assert.equal(graph.hasEdge(0, n + 5), false);
    assert.equal(graph.removeEdge(0, n - 1), true);
    assert.equal(graph.removeEdge(0, n - 1), false);
    delete (incident as { [Symbol.iterator]?: unknown })[Symbol.iterator];
    assert.equal(scans, 0, "the center's incidence list was scanned");
    assert.equal(graph.validate(), true);
  }
});

test("BUG: IncrementalSSSP keeps its table when an insertion creates a vertex", () => {
  const graph = new IncrementalSSSP();
  for (let vertex = 0; vertex + 1 < 40; vertex++) {
    graph.addEdge(vertex, vertex + 1, 1);
  }
  assert.equal(graph.distance(0, 39), 39);
  const target = graph as unknown as { dijkstra(source: number): unknown };
  const original = target.dijkstra;
  let rebuilds = 0;
  target.dijkstra = function (this: unknown, source: number): unknown {
    rebuilds++;
    return original.call(this, source);
  };
  try {
    graph.addVertex(100);
    assert.equal(graph.distance(0, 100), Infinity);
    assert.equal(graph.distance(100, 100), 0);
    graph.addEdge(39, 101, 2);
    graph.addEdge(101, 100, 0);
    assert.equal(graph.distance(0, 101), 41);
    assert.equal(graph.distance(100, 0), 41);
    assert.deepEqual(graph.path(100, 37), [100, 101, 39, 38, 37]);
    graph.addEdge(0, 100, 5);
    assert.equal(graph.distance(39, 0), 7);
    assert.equal(rebuilds, 0, "a vertex insertion discarded the distance table");
  } finally {
    delete (target as { dijkstra?: unknown }).dijkstra;
  }
  assert.equal(graph.validate(), true);
});

test("BUG: DynamicMSF weight is exact under cancellation (no running-sum drift)", () => {
  const drift = new DynamicMSF();
  drift.addEdge(0, 1, 1);
  drift.addEdge(1, 2, 1);
  drift.addEdge(2, 3, 1);
  drift.addEdge(3, 4, 1e17);
  drift.removeEdge(3, 4);
  assert.equal(drift.weight, 3);
  assert.equal(drift.validate(), true);

  const mixed = new FredericksonMSF();
  mixed.addEdge(0, 1, -1e17);
  mixed.addEdge(1, 2, 1);
  mixed.addEdge(2, 3, 1);
  mixed.addEdge(3, 4, 1e17);
  assert.equal(mixed.weight, 2);
  assert.equal(mixed.validate(), true);
});

test("BUG: DynamicMSF validate detects a forest that no longer spans a component", () => {
  const graph = new DynamicMSF();
  graph.addEdge(0, 1, 0);
  graph.addEdge(1, 2, 0);
  const internal = graph as unknown as {
    _edges: Map<number, unknown> | unknown[];
    detachTreeEdge(edge: unknown): void;
  };
  const store = internal._edges;
  internal.detachTreeEdge(store instanceof Map ? store.get(1) : store[1]);
  assert.notEqual(graph.validate(), true);
});

test("BUG: deleted edge records are released (space O(n + m), not O(history))", () => {
  for (const make of [
    () => new DynamicConnectivity(),
    () => new DecrementalForestConnectivity(),
    () => new DynamicMSF(),
    () => new DynamicAPSP(),
  ]) {
    const graph = make();
    graph.addEdge(0, 1, 1);
    for (let round = 0; round < 1000; round++) {
      graph.addEdge(1, 2, round % 5);
      graph.addEdge(0, 2, 3);
      graph.removeEdge(0, 2);
      graph.removeEdge(1, 2);
      if (graph instanceof DecrementalForestConnectivity) {
        break;
      }
    }
    const store = (graph as unknown as { _edges: { size?: number; length?: number } })
      ._edges;
    const retained = store.size ?? store.length ?? 0;
    assert.ok(retained <= graph.size, `${retained} records kept for ${graph.size} live edges`);
    assert.equal(graph.validate(), true);
  }
});

test("BUG: shortest-path validate() is read-only (does not rebuild the retired table)", () => {
  for (const graph of [new DynamicAPSP(), new IncrementalSSSP()]) {
    graph.addEdge(0, 1, 2);
    graph.addEdge(1, 2, 3);
    const internal = graph as unknown as { _tables: unknown };
    assert.equal(internal._tables, null);
    assert.equal(graph.validate(), true);
    assert.equal(internal._tables, null, "validate() populated the distance cache");
    assert.equal(graph.distance(0, 2), 5);
    assert.equal(graph.validate(), true);
  }
});

test("BUG: validate() detects a tree-edge registry that disagrees with the dynamic forest", () => {
  // Triangle: edges 0 and 1 are forest edges, edge 2 (0-2) is not.
  for (const graph of [new DynamicConnectivity(), new DynamicMSF()]) {
    graph.addEdge(0, 1, 1);
    graph.addEdge(1, 2, 1);
    graph.addEdge(0, 2, 1);
    assert.equal(graph.validate(), true);
    const internal = graph as unknown as {
      _treeEdgeIds: Set<number>;
      _forestIncident: Map<number, Set<number>>;
      _edgeNodeIds?: Map<number, unknown>;
    };
    // Claim edge 2 instead of edge 1 without touching the forest itself.
    internal._treeEdgeIds.delete(1);
    internal._treeEdgeIds.add(2);
    internal._forestIncident.get(1)?.delete(1);
    internal._forestIncident.get(2)?.delete(1);
    internal._forestIncident.get(0)?.add(2);
    internal._forestIncident.get(2)?.add(2);
    if (internal._edgeNodeIds !== undefined) {
      internal._edgeNodeIds.set(2, internal._edgeNodeIds.get(1));
      internal._edgeNodeIds.delete(1);
    }
    assert.notEqual(graph.validate(), true);
  }
});
