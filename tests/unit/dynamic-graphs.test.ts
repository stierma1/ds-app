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
