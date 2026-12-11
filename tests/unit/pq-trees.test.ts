import test from "node:test";
import assert from "node:assert/strict";

import {
  AdjacencyList,
  hasConsecutiveOnes,
  isIntervalGraph,
  PCTree,
  PlanarGraph,
  PQTree,
  testPlanarity,
} from "../../src/index.ts";

function permutations(size: number): number[][] {
  const values = Array.from({ length: size }, (_, index) => index);
  const output: number[][] = [];
  const walk = (at: number): void => {
    if (at === values.length) {
      output.push(values.slice());
      return;
    }
    for (let index = at; index < values.length; index++) {
      [values[at], values[index]] = [values[index] as number, values[at] as number];
      walk(at + 1);
      [values[at], values[index]] = [values[index] as number, values[at] as number];
    }
  };
  walk(0);
  return output;
}

function isContiguous(permutation: readonly number[], subset: ReadonlySet<number>): boolean {
  if (subset.size <= 1) {
    return true;
  }
  let first = -1;
  let last = -1;
  for (let index = 0; index < permutation.length; index++) {
    if (subset.has(permutation[index] as number)) {
      if (first < 0) {
        first = index;
      }
      last = index;
    }
  }
  return last - first + 1 === subset.size;
}

function isCircularlyContiguous(
  permutation: readonly number[],
  subset: ReadonlySet<number>,
): boolean {
  if (subset.size <= 1 || subset.size === permutation.length) {
    return true;
  }
  const marked = permutation.map((value) => subset.has(value));
  let runs = 0;
  for (let index = 0; index < marked.length; index++) {
    if (marked[index] === true && marked[(index - 1 + marked.length) % marked.length] === false) {
      runs++;
    }
  }
  return runs === 1;
}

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

function makeGraph(
  vertexCount: number,
  edges: ReadonlyArray<readonly [number, number]>,
): AdjacencyList {
  const graph = new AdjacencyList();
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    graph.addVertex(vertex);
  }
  for (const [from, to] of edges) {
    graph.addEdge(from, to);
  }
  return graph;
}

function completeGraph(size: number): Array<[number, number]> {
  const edges: Array<[number, number]> = [];
  for (let from = 0; from < size; from++) {
    for (let to = from + 1; to < size; to++) {
      edges.push([from, to]);
    }
  }
  return edges;
}

function grid(rows: number, columns: number): Array<[number, number]> {
  const edges: Array<[number, number]> = [];
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const vertex = row * columns + column;
      if (column + 1 < columns) {
        edges.push([vertex, vertex + 1]);
      }
      if (row + 1 < rows) {
        edges.push([vertex, vertex + columns]);
      }
    }
  }
  return edges;
}

function maximalPlanar(size: number): Array<[number, number]> {
  const edges: Array<[number, number]> = [
    [0, 1],
    [1, 2],
    [2, 0],
  ];
  let faces: Array<[number, number, number]> = [[0, 1, 2]];
  const random = seeded(0x71 + size);
  for (let vertex = 3; vertex < size; vertex++) {
    const at = randomInt(random, 0, faces.length - 1);
    const [a, b, c] = faces[at] as [number, number, number];
    faces.splice(at, 1);
    edges.push([a, vertex], [b, vertex], [c, vertex]);
    faces.push([a, b, vertex], [b, c, vertex], [c, a, vertex]);
  }
  return edges;
}

function wheel(rim: number): Array<[number, number]> {
  const edges: Array<[number, number]> = [];
  for (let index = 0; index < rim; index++) {
    edges.push([0, index + 1]);
    edges.push([index + 1, ((index + 1) % rim) + 1]);
  }
  return edges;
}

test("PQTree matches brute force on random consecutive constraints", () => {
  for (let size = 2; size <= 7; size++) {
    const all = permutations(size);
    const random = seeded(0x20 + size);
    const tree = new PQTree(size);
    const constraints: Set<number>[] = [];
    for (let step = 0; step < 8; step++) {
      const subset = new Set<number>();
      for (let element = 0; element < size; element++) {
        if (random() < 0.45) {
          subset.add(element);
        }
      }
      if (subset.size === 0 || subset.size === size) {
        continue;
      }
      constraints.push(subset);
      const admissible = all.filter((permutation) =>
        constraints.every((constraint) => isContiguous(permutation, constraint)));
      assert.equal(tree.reduce(subset), admissible.length > 0);
      if (admissible.length === 0) {
        assert.equal(tree.isNull(), true);
        assert.equal(tree.permutationCount, 0n);
        assert.deepEqual(tree.frontier(), []);
        assert.equal(tree.validate(), true);
        break;
      }
      assert.equal(tree.permutationCount, BigInt(admissible.length));
      assert.ok(
        admissible.some(
          (permutation) => JSON.stringify(permutation) === JSON.stringify(tree.frontier()),
        ),
      );
      assert.equal(tree.validate(), true);
    }
  }
});

test("PCTree matches circular consecutiveness by brute force", () => {
  for (let size = 1; size <= 7; size++) {
    const all = permutations(size);
    const random = seeded(0x40 + size);
    const tree = new PCTree(size);
    const constraints: Set<number>[] = [];
    for (let step = 0; step < 7; step++) {
      const subset = new Set<number>();
      for (let element = 0; element < size; element++) {
        if (random() < 0.45) {
          subset.add(element);
        }
      }
      if (subset.size === 0 || subset.size === size) {
        continue;
      }
      constraints.push(subset);
      const admissible = all.filter((permutation) =>
        constraints.every((constraint) =>
          isCircularlyContiguous(permutation, constraint)));
      assert.equal(tree.reduce(subset), admissible.length > 0);
      if (admissible.length === 0) {
        assert.equal(tree.isNull(), true);
        assert.equal(tree.permutationCount, 0n);
        assert.deepEqual(tree.frontier(), []);
        break;
      }
      assert.equal(tree.permutationCount, BigInt(admissible.length));
      assert.ok(
        admissible.some(
          (permutation) => JSON.stringify(permutation) === JSON.stringify(tree.frontier()),
        ),
      );
      assert.equal(tree.validate(), true);
    }
  }
});

test("PQTree exposes the documented example and rejects impossible reductions", () => {
  const tree = new PQTree(5);
  assert.equal(tree.frontier().length, 5);
  assert.equal(tree.permutationCount, 120n);
  assert.equal(tree.reduce([0, 1]), true);
  assert.equal(tree.reduce([1, 2]), true);
  assert.equal(tree.permutationCount, 12n);
  assert.ok(isContiguous(tree.frontier(), new Set([0, 1])));
  assert.ok(isContiguous(tree.frontier(), new Set([1, 2])));
  assert.equal(tree.reduce([0, 2]), false);
  assert.equal(tree.isNull(), true);
  assert.equal(tree.permutationCount, 0n);
  assert.deepEqual(tree.frontier(), []);
  assert.equal(tree.reduce([3]), false);
  assert.equal(tree.validate(), true);
});

test("PQTree validates node shape and previous reductions", () => {
  const shape = new PQTree(2);
  (shape as unknown as { _root: unknown })._root = {
    kind: "P",
    children: [{ kind: "leaf", element: 0 }],
  };
  assert.match(String(shape.validate()), /P node/);

  const violated = new PQTree(4);
  assert.equal(violated.reduce([0, 1]), true);
  (violated as unknown as { _root: unknown })._root = {
    kind: "P",
    children: [0, 2, 1, 3].map((element) => ({ kind: "leaf", element })),
  };
  assert.match(String(violated.validate()), /reduction/);
});

test("hasConsecutiveOnes reorders the columns", () => {
  const order = hasConsecutiveOnes(
    [
      [0, 1, 2],
      [2, 3],
      [3, 4],
    ],
    5,
  );
  assert.ok(order !== undefined);
  const positions = new Map(order.map((column, index) => [column, index]));
  for (const row of [
    [0, 1, 2],
    [2, 3],
    [3, 4],
  ]) {
    const indices = row.map((column) => positions.get(column) as number).sort((a, b) => a - b);
    assert.equal((indices[indices.length - 1] as number) - (indices[0] as number) + 1, row.length);
  }
  assert.equal(
    hasConsecutiveOnes(
      [
        [0, 1],
        [1, 2],
        [0, 2],
      ],
      3,
    ),
    undefined,
  );
  assert.deepEqual(hasConsecutiveOnes([], 3), [0, 1, 2]);
  const deduplicated = hasConsecutiveOnes([[0, 0, 1]], 3);
  assert.ok(deduplicated !== undefined);
  const deduplicatedPositions = new Map(
    deduplicated.map((column, index) => [column, index]),
  );
  assert.equal(
    Math.abs(
      (deduplicatedPositions.get(0) as number) -
        (deduplicatedPositions.get(1) as number),
    ),
    1,
  );
});

test("isIntervalGraph recognizes interval and non-interval graphs", () => {
  assert.equal(isIntervalGraph(makeGraph(4, [[0, 1], [1, 2], [2, 3]])), true);
  assert.equal(isIntervalGraph(makeGraph(4, [[0, 1], [0, 2], [0, 3]])), true);
  assert.equal(isIntervalGraph(makeGraph(3, completeGraph(3))), true);
  assert.equal(isIntervalGraph(makeGraph(4, [[0, 1], [1, 2], [2, 3], [3, 0]])), false);
  assert.equal(isIntervalGraph(makeGraph(5, completeGraph(5))), true);
});

test("testPlanarity classifies known families and validates embeddings", () => {
  const planar = [
    makeGraph(4, completeGraph(4)),
    makeGraph(9, grid(3, 3)),
    makeGraph(20, grid(4, 5)),
    makeGraph(7, wheel(6)),
    makeGraph(40, maximalPlanar(40)),
  ];
  for (const graph of planar) {
    const result = testPlanarity(graph);
    assert.equal(result.planar, true);
    assert.ok(result.embedding !== undefined);
    assert.equal(result.embedding.validate(), true);
  }

  const k5 = testPlanarity(makeGraph(5, completeGraph(5)));
  assert.equal(k5.planar, false);
  assert.ok(k5.obstruction !== undefined);
  assert.ok((k5.obstruction as unknown[]).length > 0);

  const k33Edges: Array<[number, number]> = [];
  for (let left = 0; left < 3; left++) {
    for (let right = 0; right < 3; right++) {
      k33Edges.push([left, 3 + right]);
    }
  }
  const k33 = testPlanarity(makeGraph(6, k33Edges));
  assert.equal(k33.planar, false);
  assert.ok(k33.obstruction !== undefined);
});

test("PlanarGraph.fromRotationSystem builds a combinatorial embedding", () => {
  const graph = PlanarGraph.fromRotationSystem(4, [
    [1, 3, 2],
    [0, 2, 3],
    [1, 0, 3],
    [2, 0, 1],
  ]);
  assert.equal(graph.vertexCount, 4);
  assert.equal(graph.halfEdgeCount, 12);
  assert.equal(graph.faceCount, 4);
  assert.equal(graph.validate(), true);
  assert.throws(() => PlanarGraph.fromRotationSystem(2, [[1], []]), RangeError);
});
