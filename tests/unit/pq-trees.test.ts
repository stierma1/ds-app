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
  for (let size = 2; size <= 8; size++) {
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
  for (let size = 1; size <= 8; size++) {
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

test("BUG: PQTree traversals recurse once per tree level and overflow the stack on a deep tree", () => {
  // reduce([0..i]) for i = 1, 2, ... nests one P node per reduction; at ~2·10^4 elements every
  // recursive traversal (reduce, frontier, count, validate) threw RangeError. The chain is
  // injected directly so the test stays fast.
  const depth = 50_000;
  let chain: unknown = {
    kind: "P",
    children: [
      { kind: "leaf", element: depth - 2 },
      { kind: "leaf", element: depth - 1 },
    ],
  };
  for (let element = depth - 3; element >= 0; element--) {
    chain = { kind: "P", children: [{ kind: "leaf", element }, chain] };
  }
  const tree = new PQTree(depth);
  (tree as unknown as { _root: unknown })._root = chain;
  assert.equal(tree.frontier().length, depth);
  assert.equal(tree.permutationCount, 1n << BigInt(depth - 1));
  assert.equal(tree.validate(), true);
  assert.equal(tree.reduce([depth - 1, depth - 2, depth - 3]), true);
  assert.equal(tree.reduce([0, 1]), true);
  const order = tree.frontier();
  assert.equal(order.length, depth);
  assert.ok(isContiguous(order, new Set([0, 1])));
  assert.ok(isContiguous(order, new Set([depth - 1, depth - 2, depth - 3])));
  assert.equal(tree.validate(), true);
});

test("BUG: reduce on a null tree silently accepts out-of-range and non-integer elements", () => {
  const linear = new PQTree(3);
  assert.equal(linear.reduce([0, 1]), true);
  assert.equal(linear.reduce([1, 2]), true);
  assert.equal(linear.reduce([0, 2]), false);
  assert.equal(linear.isNull(), true);
  assert.throws(() => linear.reduce([7]), RangeError);
  assert.throws(() => linear.reduce([0.5]), TypeError);
  assert.equal(linear.reduce([0]), false);

  const circular = new PCTree(4);
  assert.equal(circular.reduce([0, 1]), true);
  assert.equal(circular.reduce([1, 2]), true);
  assert.equal(circular.reduce([2, 3]), true);
  assert.equal(circular.reduce([0, 2]), false);
  assert.equal(circular.isNull(), true);
  assert.throws(() => circular.reduce([-1]), RangeError);
  assert.throws(() => circular.reduce(["a" as unknown as number]), TypeError);
  assert.equal(circular.reduce([0]), false);
});

test("BUG: testPlanarity and PlanarGraph.fromRotationSystem are quadratic in the maximum degree", () => {
  // RotationBuilder inserted each neighbour with indexOf + splice and fromRotationSystem looked
  // every half-edge up with indexOf: a star K(1,n) cost Θ(n²) array work (≈7 s at n = 2·10^5).
  const work = (leaves: number): number => {
    const edges: Array<[number, number]> = [];
    for (let leaf = 1; leaf <= leaves; leaf++) {
      edges.push([0, leaf], [leaf, (leaf % leaves) + 1]);
    }
    const graph = makeGraph(leaves + 1, edges);
    const proto = Array.prototype as unknown as Record<string, (...args: unknown[]) => unknown>;
    const names = ["indexOf", "splice", "lastIndexOf", "includes", "findIndex"];
    const originals = names.map((name) => proto[name] as (...args: unknown[]) => unknown);
    let total = 0;
    names.forEach((name, at) => {
      proto[name] = function (this: unknown[], ...args: unknown[]) {
        total += this.length;
        return (originals[at] as (...args: unknown[]) => unknown).apply(this, args);
      };
    });
    let planar = false;
    try {
      planar = testPlanarity(graph).planar;
    } finally {
      names.forEach((name, at) => {
        proto[name] = originals[at] as (...args: unknown[]) => unknown;
      });
    }
    assert.equal(planar, true);
    return total;
  };
  const small = work(1000);
  const large = work(4000);
  assert.ok(
    large <= 8 * Math.max(small, 4000),
    `array scan work for wheels with 1000 / 4000 spokes: ${small} / ${large} (quadratic grows ×16)`,
  );
});

test("BUG: isIntervalGraph is quadratic in V on many small cliques, beyond O(V + E + m²)", () => {
  // Bron-Kerbosch scored every candidate against every other candidate and rebuilt candidate
  // sets by scanning all candidates: Θ(V²) work. For m = s² disjoint copies of K_s (V = s³,
  // E ≈ s⁴/2, m² = s⁴) doubling s multiplies the documented bound by ≈16 but V² by 64.
  const disjointCliques = (size: number): AdjacencyList => {
    const cliques = size * size;
    const edges: Array<[number, number]> = [];
    for (let clique = 0; clique < cliques; clique++) {
      for (let a = 0; a < size; a++) {
        for (let b = a + 1; b < size; b++) {
          edges.push([clique * size + a, clique * size + b]);
        }
      }
    }
    return makeGraph(cliques * size, edges);
  };
  const time = (graph: AdjacencyList): number => {
    let best = Number.POSITIVE_INFINITY;
    for (let attempt = 0; attempt < 3; attempt++) {
      const start = performance.now();
      assert.equal(isIntervalGraph(graph), true);
      best = Math.min(best, performance.now() - start);
    }
    return best;
  };
  const small = time(disjointCliques(12));
  const large = time(disjointCliques(24));
  assert.ok(
    large < 32 * small + 50,
    `isIntervalGraph on 144 × K12 / 576 × K24: ${small.toFixed(1)} / ${large.toFixed(1)} ms`,
  );
});

test("BUG: PlanarGraph.fromRotationSystem accepts a non-planar rotation system and returns a graph that fails validate()", () => {
  // K4 with the same cyclic order at every vertex traces two faces (genus 1). The result used to
  // be a PlanarGraph whose validate() reported "Euler's formula does not hold".
  assert.throws(
    () =>
      PlanarGraph.fromRotationSystem(4, [
        [1, 2, 3],
        [0, 2, 3],
        [0, 1, 3],
        [0, 1, 2],
      ]),
    RangeError,
  );
  assert.throws(
    () =>
      PlanarGraph.fromRotationSystem(6, [
        [3, 4, 5],
        [3, 4, 5],
        [3, 4, 5],
        [0, 1, 2],
        [0, 1, 2],
        [0, 1, 2],
      ]),
    RangeError,
  );
  // Planar rotation systems with several components and isolated vertices still build.
  const graph = PlanarGraph.fromRotationSystem(7, [[1, 2], [2, 0], [0, 1], [], [5], [4], []]);
  assert.equal(graph.faceCount, 2);
  assert.equal(graph.validate(), true);
});

/** Returns true when `edges` form a subdivision of K5 or K3,3, else a reason. */
function kuratowskiSubdivision(edges: ReadonlyArray<readonly [number, number]>): true | string {
  const adjacency = new Map<number, number[]>();
  const keys = new Set<string>();
  for (const [a, b] of edges) {
    const key = a < b ? `${a},${b}` : `${b},${a}`;
    if (a === b || keys.has(key)) {
      return "loop or repeated edge";
    }
    keys.add(key);
    adjacency.set(a, [...(adjacency.get(a) ?? []), b]);
    adjacency.set(b, [...(adjacency.get(b) ?? []), a]);
  }
  const branch = [...adjacency.keys()].filter((vertex) => (adjacency.get(vertex) as number[]).length !== 2);
  const isBranch = new Set(branch);
  const paths: Array<[number, number]> = [];
  const used = new Set<string>();
  const key = (a: number, b: number): string => (a < b ? `${a},${b}` : `${b},${a}`);
  for (const start of branch) {
    for (const first of adjacency.get(start) as number[]) {
      if (used.has(key(start, first))) {
        continue;
      }
      used.add(key(start, first));
      let previous = start;
      let current = first;
      while (!isBranch.has(current)) {
        const next = (adjacency.get(current) as number[]).find((vertex) => vertex !== previous) as number;
        used.add(key(current, next));
        previous = current;
        current = next;
      }
      if (current === start) {
        return "a branch path returns to its start";
      }
      paths.push([start, current]);
    }
  }
  if (used.size !== keys.size) {
    return "edges outside the branch paths";
  }
  if (new Set(paths.map(([a, b]) => key(a, b))).size !== paths.length) {
    return "parallel branch paths";
  }
  const degrees = branch.map((vertex) => (adjacency.get(vertex) as number[]).length);
  if (branch.length === 5 && paths.length === 10 && degrees.every((degree) => degree === 4)) {
    return true;
  }
  if (branch.length === 6 && paths.length === 9 && degrees.every((degree) => degree === 3)) {
    const side = new Map<number, number>([[branch[0] as number, 0]]);
    const queue = [branch[0] as number];
    while (queue.length > 0) {
      const vertex = queue.pop() as number;
      for (const [a, b] of paths) {
        const other = a === vertex ? b : b === vertex ? a : undefined;
        if (other === undefined) {
          continue;
        }
        if (!side.has(other)) {
          side.set(other, 1 - (side.get(vertex) as number));
          queue.push(other);
        } else if (side.get(other) === side.get(vertex)) {
          return "K3,3 branch graph is not bipartite";
        }
      }
    }
    return side.size === 6 ? true : "K3,3 branch graph is disconnected";
  }
  return `not K5 or K3,3: ${branch.length} branch vertices, ${paths.length} paths`;
}

test("testPlanarity certifies every answer: Kuratowski obstructions and Euler-exact embeddings", () => {
  const random = seeded(0x9a1a);
  const petersen: Array<[number, number]> = [];
  for (let index = 0; index < 5; index++) {
    petersen.push([index, (index + 1) % 5], [index, index + 5], [index + 5, ((index + 2) % 5) + 5]);
  }
  const cases: Array<[number, Array<[number, number]>]> = [
    [5, completeGraph(5)],
    [10, petersen],
    [8, completeGraph(8)],
  ];
  for (let round = 0; round < 250; round++) {
    const size = randomInt(random, 1, 9);
    const density = random();
    const edges: Array<[number, number]> = [];
    for (let from = 0; from < size; from++) {
      for (let to = from + 1; to < size; to++) {
        if (random() < density) {
          edges.push(random() < 0.5 ? [from, to] : [to, from]);
        }
      }
    }
    cases.push([size, edges]);
  }
  let nonPlanar = 0;
  for (const [size, edges] of cases) {
    const graph = makeGraph(size, edges);
    if (size > 0 && random() < 0.3) {
      graph.addEdge(0, 0); // self-loops are ignored
    }
    const simple = new Set(edges.map(([a, b]) => (a < b ? `${a},${b}` : `${b},${a}`)));
    const result = testPlanarity(graph);
    if (result.planar) {
      const embedding = result.embedding as PlanarGraph;
      assert.equal(embedding.validate(), true);
      assert.equal(embedding.vertexCount, size);
      assert.equal(embedding.halfEdgeCount, 2 * simple.size);
      for (const halfEdge of embedding.halfEdges()) {
        const a = embedding.source(halfEdge);
        const b = embedding.target(halfEdge);
        assert.ok(simple.has(a < b ? `${a},${b}` : `${b},${a}`));
      }
    } else {
      nonPlanar++;
      const obstruction = (result.obstruction ?? []).map(
        (edge) => [edge.from as number, edge.to as number] as [number, number],
      );
      for (const [a, b] of obstruction) {
        assert.ok(simple.has(a < b ? `${a},${b}` : `${b},${a}`), "obstruction edge is in the graph");
      }
      assert.equal(kuratowskiSubdivision(obstruction), true);
    }
  }
  assert.ok(nonPlanar > 20);
});

test("isIntervalGraph matches chordal + asteroidal-triple-free brute force (Lekkerkerker-Boland)", () => {
  const random = seeded(0x1e7);
  const brute = (size: number, adjacency: Array<Set<number>>): boolean => {
    const alive = new Set(Array.from({ length: size }, (_, vertex) => vertex));
    while (alive.size > 0) {
      const simplicial = [...alive].find((vertex) => {
        const around = [...(adjacency[vertex] as Set<number>)].filter((other) => alive.has(other));
        return around.every((a) => around.every((b) => a === b || (adjacency[a] as Set<number>).has(b)));
      });
      if (simplicial === undefined) {
        return false;
      }
      alive.delete(simplicial);
    }
    const avoids = (from: number, to: number, blocker: number): boolean => {
      const banned = new Set([blocker, ...(adjacency[blocker] as Set<number>)]);
      const seen = new Set([from]);
      const stack = [from];
      while (stack.length > 0) {
        const vertex = stack.pop() as number;
        if (vertex === to) {
          return true;
        }
        for (const next of adjacency[vertex] as Set<number>) {
          if (!banned.has(next) && !seen.has(next)) {
            seen.add(next);
            stack.push(next);
          }
        }
      }
      return false;
    };
    for (let x = 0; x < size; x++) {
      for (let y = x + 1; y < size; y++) {
        for (let z = y + 1; z < size; z++) {
          const independent = ![[x, y], [x, z], [y, z]].some(([a, b]) => (adjacency[a as number] as Set<number>).has(b as number));
          if (independent && avoids(x, y, z) && avoids(x, z, y) && avoids(y, z, x)) {
            return false;
          }
        }
      }
    }
    return true;
  };
  let positives = 0;
  for (let round = 0; round < 400; round++) {
    const size = randomInt(random, 0, 8);
    const adjacency = Array.from({ length: size }, () => new Set<number>());
    const join = (a: number, b: number): void => {
      adjacency[a]?.add(b);
      adjacency[b]?.add(a);
    };
    if (round % 3 === 0) {
      // chordal: attach each vertex to a clique among its predecessor's neighbourhood
      for (let vertex = 1; vertex < size; vertex++) {
        const anchor = randomInt(random, 0, vertex - 1);
        join(vertex, anchor);
        for (const other of [...(adjacency[anchor] as Set<number>)]) {
          if (other < vertex && random() < 0.5 && [...(adjacency[vertex] as Set<number>)].every((w) => w === other || (adjacency[other] as Set<number>).has(w))) {
            join(vertex, other);
          }
        }
      }
    } else {
      const density = random();
      for (let a = 0; a < size; a++) {
        for (let b = a + 1; b < size; b++) {
          if (random() < density) {
            join(a, b);
          }
        }
      }
    }
    const edges: Array<[number, number]> = [];
    adjacency.forEach((around, a) => {
      for (const b of around) {
        if (a < b) {
          edges.push([a, b]);
        }
      }
    });
    const graph = makeGraph(size, edges);
    if (size > 0 && round % 5 === 0) {
      graph.addEdge(0, 0);
    }
    const expected = brute(size, adjacency);
    positives += expected ? 1 : 0;
    assert.equal(isIntervalGraph(graph), expected, JSON.stringify(edges));
  }
  assert.ok(positives > 50 && positives < 380);
});
