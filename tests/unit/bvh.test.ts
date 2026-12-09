import test from "node:test";
import assert from "node:assert/strict";

import { BVH } from "../../src/r-trees/bvh.ts";
import type { BVHBuild, RayHit } from "../../src/r-trees/types.ts";
import type { Bounds, Point } from "../../src/core/index.ts";
import { ConcurrentModificationError } from "../../src/core/index.ts";

interface ModelEntry {
  bounds: Bounds;
  value: string;
  seq: number;
}

const BUILDS: readonly BVHBuild[] = ["sah", "median", "lbvh"];
const LEAF_SIZES = [1, 2, 4, 8];
const DIMENSIONS = [2, 3];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function box(min: Point, max: Point): Bounds {
  return { min: [...min], max: [...max] };
}

function intersects(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.max[axis] as number) < (b.min[axis] as number) ||
      (a.min[axis] as number) > (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function containsBox(outer: Bounds, inner: Bounds): boolean {
  for (let axis = 0; axis < outer.min.length; axis++) {
    if (
      (inner.min[axis] as number) < (outer.min[axis] as number) ||
      (inner.max[axis] as number) > (outer.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

function sameBox(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (a.min[axis] !== b.min[axis] || a.max[axis] !== b.max[axis]) {
      return false;
    }
  }
  return true;
}

function boxDistance(point: Point, bounds: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const c = point[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const gap = c < min ? min - c : c > max ? c - max : 0;
    sum += gap * gap;
  }
  return Math.sqrt(sum);
}

/** Independent brute-force slab test. */
function bruteSlab(
  origin: Point,
  direction: Point,
  maxDistance: number,
  bounds: Bounds,
): [number, number] | null {
  let enter = -Infinity;
  let exit = Infinity;
  for (let axis = 0; axis < origin.length; axis++) {
    const o = origin[axis] as number;
    const d = direction[axis] as number;
    const lo = bounds.min[axis] as number;
    const hi = bounds.max[axis] as number;
    if (d === 0) {
      if (o < lo || o > hi) {
        return null;
      }
      continue;
    }
    const a = (lo - o) / d;
    const b = (hi - o) / d;
    enter = Math.max(enter, Math.min(a, b));
    exit = Math.min(exit, Math.max(a, b));
  }
  const tMin = Math.max(0, enter);
  const tMax = Math.min(exit, maxDistance);
  return tMin <= tMax ? [tMin + 0, tMax + 0] : null;
}

function bruteRaycast(
  model: readonly ModelEntry[],
  origin: Point,
  direction: Point,
  maxDistance: number,
): RayHit<string>[] {
  const hits: Array<RayHit<string> & { seq: number }> = [];
  for (const entry of model) {
    const interval = bruteSlab(origin, direction, maxDistance, entry.bounds);
    if (interval !== null) {
      hits.push({ value: entry.value, tMin: interval[0], tMax: interval[1], seq: entry.seq });
    }
  }
  hits.sort((a, b) => a.tMin - b.tMin || a.seq - b.seq);
  return hits.map(({ value, tMin, tMax }) => ({ value, tMin, tMax }));
}

function bruteSearch(model: readonly ModelEntry[], query: Bounds): string[] {
  return model.filter((entry) => intersects(entry.bounds, query)).map((entry) => entry.value);
}

function bruteDistances(
  model: readonly ModelEntry[],
  point: Point,
): Array<{ value: string; distance: number }> {
  return model
    .map((entry) => ({ value: entry.value, distance: boxDistance(point, entry.bounds), seq: entry.seq }))
    .sort((a, b) => a.distance - b.distance || a.seq - b.seq)
    .map(({ value, distance }) => ({ value, distance }));
}

function bruteOverlaps(
  a: readonly ModelEntry[],
  b: readonly ModelEntry[],
): Array<[string, string]> {
  const pairs: Array<[string, string]> = [];
  for (const x of a) {
    for (const y of b) {
      if (intersects(x.bounds, y.bounds)) {
        pairs.push([x.value, y.value]);
      }
    }
  }
  return pairs;
}

function bruteSelf(model: readonly ModelEntry[]): Array<[string, string]> {
  const pairs: Array<[string, string]> = [];
  for (let i = 0; i < model.length; i++) {
    for (let j = i + 1; j < model.length; j++) {
      const a = model[i] as ModelEntry;
      const b = model[j] as ModelEntry;
      if (intersects(a.bounds, b.bounds)) {
        pairs.push([a.value, b.value]);
      }
    }
  }
  return pairs;
}

/** Random integer-grid boxes (so touching faces and grazing rays are exact). */
function randomBox(random: () => number, d: number, extent: number, maxSize: number): Bounds {
  const min: number[] = [];
  const max: number[] = [];
  for (let axis = 0; axis < d; axis++) {
    const lo = Math.floor(random() * extent);
    const size = Math.floor(random() * (maxSize + 1));
    min.push(lo);
    max.push(lo + size);
  }
  return { min, max };
}

/**
 * Mixed data: uniform boxes, a tight cluster, exact duplicates, degenerate (point/flat) boxes, and
 * boxes touching their neighbours on a face.
 */
function mixedData(random: () => number, d: number, n: number, prefix = "v"): ModelEntry[] {
  const model: ModelEntry[] = [];
  const push = (bounds: Bounds): void => {
    model.push({ bounds, value: `${prefix}${model.length}`, seq: model.length });
  };
  for (let index = 0; index < n; index++) {
    const kind = random();
    if (kind < 0.45) {
      push(randomBox(random, d, 100, 12));
    } else if (kind < 0.7) {
      // Cluster near (40, 40, ...).
      const min = Array.from({ length: d }, () => 40 + Math.floor(random() * 6));
      push(box(min, min.map((c) => c + Math.floor(random() * 3))));
    } else if (kind < 0.8 && model.length > 0) {
      const source = model[Math.floor(random() * model.length)] as ModelEntry;
      push(box(source.bounds.min, source.bounds.max));
    } else if (kind < 0.9 && model.length > 0) {
      // Touching: starts exactly where another box ends on one axis.
      const source = model[Math.floor(random() * model.length)] as ModelEntry;
      const axis = Math.floor(random() * d);
      const min = [...source.bounds.min];
      const max = [...source.bounds.max];
      const width = max[axis]! - min[axis]!;
      min[axis] = source.bounds.max[axis] as number;
      max[axis] = (source.bounds.max[axis] as number) + width + 1;
      push(box(min, max));
    } else {
      const point = Array.from({ length: d }, () => Math.floor(random() * 100));
      push(box(point, point));
    }
  }
  return model;
}

function makeTree(model: readonly ModelEntry[], d: number, build: BVHBuild, leafSize: number): BVH<string> {
  const tree = new BVH<string>({ dimensions: d, build, leafSize });
  tree.build(model.map((entry) => [entry.bounds, entry.value] as const));
  return tree;
}

function randomPoint(random: () => number, d: number, lo = -20, hi = 120): number[] {
  return Array.from({ length: d }, () => lo + random() * (hi - lo));
}

function randomRays(
  random: () => number,
  d: number,
  model: readonly ModelEntry[],
  count: number,
): Array<{ origin: number[]; direction: number[]; maxDistance: number }> {
  const rays: Array<{ origin: number[]; direction: number[]; maxDistance: number }> = [];
  for (let index = 0; index < count; index++) {
    let origin: number[];
    const kind = index % 4;
    if (kind === 1 && model.length > 0) {
      // Origin inside a box.
      const entry = model[Math.floor(random() * model.length)] as ModelEntry;
      origin = entry.bounds.min.map((lo, axis) => (lo + (entry.bounds.max[axis] as number)) / 2);
    } else if (kind === 2 && model.length > 0) {
      // Integer origin on a box face, often with a zero component along that axis: grazing rays.
      const entry = model[Math.floor(random() * model.length)] as ModelEntry;
      origin = entry.bounds.min.map((lo) => lo - Math.floor(random() * 20));
      const axis = Math.floor(random() * d);
      origin[axis] = random() < 0.5 ? (entry.bounds.min[axis] as number) : (entry.bounds.max[axis] as number);
    } else {
      origin = randomPoint(random, d);
    }
    let direction = Array.from({ length: d }, () => Math.round((random() * 2 - 1) * 4));
    if (kind === 2) {
      direction[Math.floor(random() * d)] = 0;
    }
    if (random() < 0.3) {
      direction[Math.floor(random() * d)] = 0;
    }
    if (direction.every((c) => c === 0)) {
      direction = direction.map((_, axis) => (axis === 0 ? 1 : 0));
    }
    const pick = random();
    const maxDistance = pick < 0.5 ? Infinity : pick < 0.75 ? random() * 10 : pick < 0.9 ? 0 : 3;
    rays.push({ origin, direction, maxDistance });
  }
  return rays;
}

interface InternalNode {
  bounds: Bounds;
  leaf: boolean;
  entries: Array<{ bounds: Bounds }>;
  left: InternalNode | null;
  right: InternalNode | null;
}

function internals(tree: BVH<string>): { root: InternalNode | null; _size: number } {
  return tree as unknown as { root: InternalNode | null; _size: number };
}

function visited(tree: BVH<unknown>): number {
  return (tree as unknown as { _nodesVisited: number })._nodesVisited;
}

function shape(node: InternalNode | null): string {
  if (node === null) {
    return "-";
  }
  return node.leaf ? `L${node.entries.length}` : `(${shape(node.left)},${shape(node.right)})`;
}

function assertEntriesInsideAncestors(tree: BVH<string>): void {
  const root = internals(tree).root;
  if (root === null) {
    return;
  }
  const stack: Array<[InternalNode, InternalNode[]]> = [[root, []]];
  while (stack.length > 0) {
    const [node, ancestors] = stack.pop() as [InternalNode, InternalNode[]];
    const chain = [...ancestors, node];
    if (node.leaf) {
      for (const entry of node.entries) {
        for (const ancestor of chain) {
          assert.ok(containsBox(ancestor.bounds, entry.bounds), "entry escapes an ancestor box");
        }
      }
    } else {
      stack.push([node.left as InternalNode, chain], [node.right as InternalNode, chain]);
    }
  }
}

function assertQueryParity(
  tree: BVH<string>,
  model: readonly ModelEntry[],
  random: () => number,
  d: number,
  label: string,
): void {
  assert.equal(tree.validate(), true, label);
  assert.equal(tree.size, model.length, label);
  assert.deepEqual(tree.toArray(), model.map((entry) => entry.value), label);
  for (let index = 0; index < 12; index++) {
    const query = randomBox(random, d, 110, 30);
    assert.deepEqual(tree.search(query), bruteSearch(model, query), `${label} search`);
  }
  for (let index = 0; index < 8; index++) {
    const point = randomPoint(random, d);
    const k = 1 + Math.floor(random() * 7);
    assert.deepEqual(tree.nearest(point, k), bruteDistances(model, point).slice(0, k), `${label} nearest`);
    const radius = random() * 15;
    assert.deepEqual(
      tree.range(point, radius),
      bruteDistances(model, point).filter((result) => result.distance <= radius),
      `${label} range`,
    );
  }
}

test("BVH: contract basics", () => {
  const tree = new BVH<string>({ dimensions: 2 });
  assert.equal(tree.dimensions, 2);
  assert.equal(tree.buildMethod, "sah");
  assert.equal(tree.leafSize, 4);
  assert.equal(tree.height, 0);
  assert.equal(tree.size, 0);
  assert.equal(tree.isEmpty(), true);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.search(box([0, 0], [1, 1])), []);
  assert.deepEqual(tree.nearest([0, 0]), []);
  assert.deepEqual(tree.raycast([0, 0], [1, 0]), []);
  assert.deepEqual(tree.selfOverlaps(), []);
  assert.equal(tree.delete(box([0, 0], [1, 1])), false);

  tree.insert(box([0, 0], [1, 1]), "a");
  assert.equal(tree.height, 1);
  tree.insert(box([5, 5], [6, 6]), "b");
  tree.insert(box([0, 0], [1, 1]), "c");
  assert.deepEqual(tree.toArray(), ["a", "b", "c"]);
  assert.deepEqual([...tree], ["a", "b", "c"]);
  assert.equal(tree.size, 3);
  assert.deepEqual(tree.search(box([0.5, 0.5], [0.5, 0.5])), ["a", "c"]);
  assert.deepEqual(tree.nearest([0, 0], 2), [
    { value: "a", distance: 0 },
    { value: "c", distance: 0 },
  ]);

  const iterator = tree[Symbol.iterator]();
  iterator.next();
  tree.insert(box([2, 2], [3, 3]), "d");
  assert.throws(() => iterator.next(), ConcurrentModificationError);

  // delete removes the earliest equal entry; with a value only that value.
  assert.equal(tree.delete(box([0, 0], [1, 1]), "c"), true);
  assert.deepEqual(tree.toArray(), ["a", "b", "d"]);
  assert.equal(tree.delete(box([0, 0], [1, 1]), "zzz"), false);
  assert.equal(tree.delete(box([0, 0], [1, 1])), true);
  assert.deepEqual(tree.toArray(), ["b", "d"]);
  assert.equal(tree.validate(), true);

  tree.clear();
  assert.equal(tree.size, 0);
  assert.equal(tree.height, 0);
  assert.equal(tree.validate(), true);

  const leafy = new BVH<number>({ dimensions: 1, build: "median", leafSize: 4 });
  leafy.build([[box([0], [1]), 1], [box([2], [3]), 2], [box([4], [5]), 3], [box([6], [7]), 4]]);
  assert.equal(leafy.height, 1);
  leafy.insert(box([8], [9]), 5);
  assert.equal(leafy.height, 2);
  assert.equal(leafy.validate(), true);
});

test("BVH: option and argument validation", () => {
  assert.throws(() => new BVH(undefined as never), TypeError);
  assert.throws(() => new BVH({} as never), TypeError);
  assert.throws(() => new BVH({ dimensions: 0 }), RangeError);
  assert.throws(() => new BVH({ dimensions: 1.5 }), TypeError);
  assert.throws(() => new BVH({ dimensions: 2, build: "octree" as never }), RangeError);
  assert.throws(() => new BVH({ dimensions: 2, build: 3 as never }), TypeError);
  assert.throws(() => new BVH({ dimensions: 2, leafSize: 0 }), RangeError);
  assert.throws(() => new BVH({ dimensions: 2, leafSize: 2.5 }), TypeError);
  assert.throws(() => new BVH({ dimensions: 2, leafSize: "4" as never }), TypeError);
  for (const build of BUILDS) {
    assert.equal(new BVH({ dimensions: 3, build }).buildMethod, build);
  }

  const tree = new BVH<string>({ dimensions: 2 });
  assert.throws(() => tree.insert(box([0, 0], [1, 1]), undefined as never), TypeError);
  assert.throws(() => tree.insert(box([0], [1]), "x"), RangeError);
  assert.throws(() => tree.insert(box([2, 0], [1, 1]), "x"), RangeError);
  assert.throws(() => tree.insert(box([0, NaN], [1, 1]), "x"), TypeError);
  assert.throws(() => tree.insert(null as never, "x"), TypeError);
  assert.throws(() => tree.search(box([0], [1])), RangeError);
  assert.throws(() => tree.delete(box([0], [1])), RangeError);
  assert.throws(() => tree.nearest([0, 0], -1), RangeError);
  assert.throws(() => tree.nearest([0, 0], 1.5), TypeError);
  assert.throws(() => tree.nearest([0]), RangeError);
  assert.throws(() => tree.range([0, 0], -1), RangeError);
  assert.throws(() => tree.range([0, 0], NaN), TypeError);

  assert.throws(() => tree.raycast([0, 0], [0, 0]), RangeError);
  assert.throws(() => tree.raycast([0], [1, 0]), RangeError);
  assert.throws(() => tree.raycast([0, 0], [1]), RangeError);
  assert.throws(() => tree.raycast([Infinity, 0], [1, 0]), TypeError);
  assert.throws(() => tree.raycast([0, 0], [NaN, 1]), TypeError);
  assert.throws(() => tree.raycast([0, 0], [1, 0], NaN), TypeError);
  assert.throws(() => tree.raycast([0, 0], [1, 0], "5" as never), TypeError);
  assert.throws(() => tree.raycast([0, 0], [1, 0], -1), RangeError);
  assert.deepEqual(tree.raycast([0, 0], [1, 0], Infinity), []);

  assert.throws(() => tree.overlaps({} as never), TypeError);
  assert.throws(() => tree.overlaps(new BVH<string>({ dimensions: 3 })), RangeError);

  // build is atomic.
  tree.build([[box([0, 0], [1, 1]), "a"], [box([2, 2], [3, 3]), "b"]]);
  const before = tree.serialize();
  assert.throws(
    () => tree.build([[box([0, 0], [1, 1]), "x"], [box([0], [1]), "y"]] as never),
    RangeError,
  );
  assert.throws(() => tree.build([[box([0, 0], [1, 1]), undefined]] as never), TypeError);
  assert.throws(() => tree.build([[box([0, 0], [1, 1])]] as never), TypeError);
  assert.throws(() => tree.build(42 as never), TypeError);
  assert.equal(tree.serialize(), before);
  assert.equal(tree.validate(), true);
  tree.build([]);
  assert.equal(tree.size, 0);
  assert.equal(tree.height, 0);
});

test("BVH: raycast semantics on hand-made cases", () => {
  const tree = new BVH<string>({ dimensions: 2, leafSize: 1 });
  tree.build([
    [box([2, 0], [4, 2]), "a"],
    [box([6, -1], [7, 1]), "b"],
    [box([0, 2], [1, 3]), "above"],
    [box([-3, -1], [-2, 1]), "behind"],
  ]);
  // Origin outside, along +x.
  assert.deepEqual(tree.raycast([0, 1], [1, 0]), [
    { value: "a", tMin: 2, tMax: 4 },
    { value: "b", tMin: 6, tMax: 7 },
  ]);
  // maxDistance clips tMax and drops farther boxes.
  assert.deepEqual(tree.raycast([0, 1], [1, 0], 3), [{ value: "a", tMin: 2, tMax: 3 }]);
  assert.deepEqual(tree.raycast([0, 1], [1, 0], 2), [{ value: "a", tMin: 2, tMax: 2 }]);
  // Origin inside: tMin = 0. Direction scale changes the parameterization.
  assert.deepEqual(tree.raycast([3, 1], [2, 0]), [
    { value: "a", tMin: 0, tMax: 0.5 },
    { value: "b", tMin: 1.5, tMax: 2 },
  ]);
  // Grazing the top face y = 2 of "a" and the bottom face of "above" (zero y component).
  assert.deepEqual(
    tree.raycast([-1, 2], [1, 0]).map((hit) => hit.value),
    ["above", "a"],
  );
  // Corner graze.
  assert.deepEqual(tree.raycast([0, -2], [1, 1]).map((hit) => hit.value), ["a"]);
  // Zero maxDistance only reports boxes containing the origin.
  assert.deepEqual(tree.raycast([2, 1], [1, 0], 0), [{ value: "a", tMin: 0, tMax: 0 }]);
});

for (const d of DIMENSIONS) {
  for (const build of BUILDS) {
    for (const leafSize of LEAF_SIZES) {
      const label = `d=${d} ${build} leafSize=${leafSize}`;

      test(`BVH ${label}: queries, raycast, and overlaps match brute force`, () => {
        const random = seeded(1000 + d * 97 + leafSize * 13 + BUILDS.indexOf(build) * 7);
        const model = mixedData(random, d, 160);
        const tree = makeTree(model, d, build, leafSize);
        assertQueryParity(tree, model, random, d, label);
        assertEntriesInsideAncestors(tree);

        for (const ray of randomRays(random, d, model, 80)) {
          assert.deepEqual(
            tree.raycast(ray.origin, ray.direction, ray.maxDistance),
            bruteRaycast(model, ray.origin, ray.direction, ray.maxDistance),
            `${label} raycast ${JSON.stringify(ray)}`,
          );
          assert.ok(visited(tree) >= 1);
        }

        const otherModel = mixedData(random, d, 90, "w");
        const other = makeTree(otherModel, d, BUILDS[(BUILDS.indexOf(build) + 1) % 3] as BVHBuild, 3);
        assert.deepEqual(tree.overlaps(other), bruteOverlaps(model, otherModel), `${label} overlaps`);
        assert.deepEqual(other.overlaps(tree), bruteOverlaps(otherModel, model), `${label} overlaps reversed`);
        assert.deepEqual(tree.overlaps(tree), bruteOverlaps(model, model), `${label} overlaps self`);
        assert.deepEqual(tree.selfOverlaps(), bruteSelf(model), `${label} selfOverlaps`);
        assert.deepEqual(
          tree.overlaps(new BVH<string>({ dimensions: d })),
          [],
        );
      });

      test(`BVH ${label}: refit after random motion`, () => {
        const random = seeded(5000 + d * 31 + leafSize * 3 + BUILDS.indexOf(build));
        const model = mixedData(random, d, 120);
        // Duplicate values exercise insertion-order matching.
        (model[5] as ModelEntry).value = "dup";
        (model[50] as ModelEntry).value = "dup";
        (model[90] as ModelEntry).value = "dup";
        const tree = makeTree(model, d, build, leafSize);
        const topology = shape(internals(tree).root);
        const height = tree.height;

        for (let round = 0; round < 3; round++) {
          for (const entry of model) {
            const shift = Array.from({ length: d }, () => Math.floor((random() - 0.5) * 40));
            const grow = Array.from({ length: d }, () => Math.floor(random() * 5));
            entry.bounds = box(
              entry.bounds.min.map((c, axis) => c + (shift[axis] as number)),
              entry.bounds.max.map((c, axis) => c + (shift[axis] as number) + (grow[axis] as number)),
            );
          }
          // Shuffle non-duplicate order; duplicates keep relative order.
          const input = model.map((entry) => [entry.bounds, entry.value] as const);
          const dupIndexes = input.flatMap((pair, index) => (pair[1] === "dup" ? [index] : []));
          const dups = dupIndexes.map((index) => input[index]);
          for (let i = input.length - 1; i > 0; i--) {
            const j = Math.floor(random() * (i + 1));
            [input[i], input[j]] = [input[j]!, input[i]!];
          }
          const newDupSlots = input.flatMap((pair, index) => (pair[1] === "dup" ? [index] : []));
          newDupSlots.forEach((slot, k) => {
            input[slot] = dups[k]!;
          });
          tree.refit(input);
          assert.equal(shape(internals(tree).root), topology, `${label} topology kept`);
          assert.equal(tree.height, height);
          assertEntriesInsideAncestors(tree);
          assertQueryParity(tree, model, random, d, `${label} refit`);
          for (const ray of randomRays(random, d, model, 20)) {
            assert.deepEqual(
              tree.raycast(ray.origin, ray.direction, ray.maxDistance),
              bruteRaycast(model, ray.origin, ray.direction, ray.maxDistance),
            );
          }
          assert.deepEqual(tree.selfOverlaps(), bruteSelf(model));
        }
      });

      test(`BVH ${label}: randomized insert/delete model`, () => {
        const random = seeded(9000 + d * 17 + leafSize * 5 + BUILDS.indexOf(build) * 11);
        const initial = mixedData(random, d, 40);
        const tree = makeTree(initial, d, build, leafSize);
        let model: ModelEntry[] = initial.map((entry) => ({ ...entry }));
        let seq = model.length;
        for (let step = 0; step < 400; step++) {
          const op = random();
          if (op < 0.5 || model.length === 0) {
            const bounds =
              model.length > 0 && random() < 0.2
                ? box((model[Math.floor(random() * model.length)] as ModelEntry).bounds.min,
                  (model[Math.floor(random() * model.length)] as ModelEntry).bounds.min)
                : randomBox(random, d, 100, 10);
            // Repair a possibly inverted box built from two corners.
            const fixed = box(
              bounds.min.map((c, axis) => Math.min(c, bounds.max[axis] as number)),
              bounds.min.map((c, axis) => Math.max(c, bounds.max[axis] as number)),
            );
            const value = random() < 0.1 ? "same" : `i${seq}`;
            tree.insert(fixed, value);
            model.push({ bounds: fixed, value, seq: seq++ });
          } else if (op < 0.9) {
            const target = model[Math.floor(random() * model.length)] as ModelEntry;
            const withValue = random() < 0.5;
            const expected = model.find(
              (entry) => sameBox(entry.bounds, target.bounds) && (!withValue || entry.value === target.value),
            ) as ModelEntry;
            assert.equal(tree.delete(target.bounds, withValue ? target.value : undefined), true);
            model = model.filter((entry) => entry !== expected);
          } else {
            assert.equal(tree.delete(randomBox(random, d, 100, 10), "missing"), false);
          }
          assert.equal(tree.validate(), true, `${label} step ${step}`);
          assert.equal(tree.size, model.length);
          if (step % 50 === 0) {
            assertQueryParity(tree, model, random, d, `${label} step ${step}`);
            assert.deepEqual(tree.selfOverlaps(), bruteSelf(model));
            const ray = randomRays(random, d, model, 1)[0]!;
            assert.deepEqual(
              tree.raycast(ray.origin, ray.direction, ray.maxDistance),
              bruteRaycast(model, ray.origin, ray.direction, ray.maxDistance),
            );
          }
        }
        assertQueryParity(tree, model, random, d, `${label} final`);
        while (model.length > 0) {
          const target = model[Math.floor(random() * model.length)] as ModelEntry;
          assert.equal(tree.delete(target.bounds, target.value), true);
          const removed = model.find((e) => sameBox(e.bounds, target.bounds) && e.value === target.value);
          model = model.filter((entry) => entry !== removed);
          assert.equal(tree.validate(), true);
        }
        assert.equal(tree.size, 0);
        assert.equal(tree.height, 0);
      });
    }
  }
}

test("BVH: refit rejects mismatched entries atomically", () => {
  const tree = new BVH<string>({ dimensions: 2, leafSize: 2 });
  const entries: Array<[Bounds, string]> = [
    [box([0, 0], [1, 1]), "a"],
    [box([2, 2], [3, 3]), "b"],
    [box([4, 4], [5, 5]), "a"],
    [box([6, 6], [7, 7]), "c"],
  ];
  tree.build(entries);
  const before = tree.serialize();
  const moved = (value: string, at: number): [Bounds, string] => [box([at, at], [at + 1, at + 1]), value];

  // Missing value.
  assert.throws(() => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12)]), RangeError);
  // Extra copy of a duplicate value.
  assert.throws(
    () => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12), moved("c", 13), moved("a", 14)]),
    RangeError,
  );
  // Unknown value.
  assert.throws(() => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12), moved("z", 13)]), RangeError);
  // Replaced value (right count, wrong set).
  assert.throws(() => tree.refit([moved("a", 10), moved("b", 11), moved("b", 12), moved("c", 13)]), RangeError);
  // Wrong dimension and inverted bounds.
  assert.throws(
    () => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12), [box([1], [2]), "c"]]),
    RangeError,
  );
  assert.throws(
    () => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12), [box([3, 3], [2, 2]), "c"]]),
    RangeError,
  );
  assert.throws(
    () => tree.refit([moved("a", 10), moved("b", 11), moved("a", 12), [box([NaN, 3], [2, 2]), "c"]]),
    TypeError,
  );
  assert.throws(() => tree.refit([moved("a", 10), "oops"] as never), TypeError);
  assert.throws(() => tree.refit(null as never), TypeError);
  assert.equal(tree.serialize(), before);
  assert.equal(tree.validate(), true);

  // Duplicates are matched in insertion order.
  tree.refit([moved("c", 20), moved("a", 21), moved("b", 22), moved("a", 23)]);
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.toArray(), ["a", "b", "a", "c"]);
  assert.deepEqual(tree.search(box([21.5, 21.5], [21.5, 21.5])), ["a"]);
  const serialized = JSON.parse(tree.serialize()) as { entries: Array<[Bounds, string]> };
  assert.deepEqual(serialized.entries.map(([b]) => b.min[0]), [21, 22, 23, 20]);

  const empty = new BVH<string>({ dimensions: 2 });
  empty.refit([]);
  assert.throws(() => empty.refit([moved("a", 1)]), RangeError);
});

test("BVH: selfOverlaps and overlaps(this) with duplicates and touching boxes", () => {
  for (const build of BUILDS) {
    const tree = new BVH<string>({ dimensions: 2, build, leafSize: 2 });
    tree.build([
      [box([0, 0], [1, 1]), "a"],
      [box([0, 0], [1, 1]), "b"],
      [box([1, 0], [2, 1]), "touch"],
      [box([5, 5], [5, 5]), "point"],
      [box([5, 5], [6, 6]), "corner"],
      [box([10, 10], [11, 11]), "alone"],
    ]);
    assert.deepEqual(tree.selfOverlaps(), [
      ["a", "b"],
      ["a", "touch"],
      ["b", "touch"],
      ["point", "corner"],
    ]);
    const all = tree.overlaps(tree);
    assert.equal(all.length, 6 + 2 * 4);
    assert.ok(all.some(([x, y]) => x === "alone" && y === "alone"));
  }
  // Clustered data with many overlaps.
  const random = seeded(77);
  const model: ModelEntry[] = [];
  for (let index = 0; index < 300; index++) {
    const min = [Math.floor(random() * 10), Math.floor(random() * 10), Math.floor(random() * 10)];
    model.push({ bounds: box(min, min.map((c) => c + Math.floor(random() * 3))), value: `c${index}`, seq: index });
  }
  for (const build of BUILDS) {
    const tree = makeTree(model, 3, build, 4);
    assert.deepEqual(tree.selfOverlaps(), bruteSelf(model));
  }
});

test("BVH: deep insert-built trees do not overflow the stack", () => {
  const tree = new BVH<number>({ dimensions: 2, leafSize: 1 });
  const n = 3000;
  for (let index = 0; index < n; index++) {
    tree.insert(box([index, 0], [index + 0.5, 1]), index);
  }
  assert.equal(tree.validate(), true);
  assert.ok(tree.height >= 12);
  assert.deepEqual(tree.search(box([10, 0], [11, 0])), [10, 11]);
  assert.equal(tree.raycast([-1, 0.5], [1, 0]).length, n);
  assert.equal(tree.selfOverlaps().length, 0);
  assert.deepEqual(tree.nearest([1500.2, 3], 1)[0]?.value, 1500);
  for (let index = 0; index < n; index += 2) {
    assert.equal(tree.delete(box([index, 0], [index + 0.5, 1])), true);
  }
  assert.equal(tree.size, n / 2);
  assert.equal(tree.validate(), true);
});

/** Bounding boxes of a deterministic, non-uniform triangle mesh. */
function benchmarkMesh(): Array<readonly [Bounds, number]> {
  const out: Array<readonly [Bounds, number]> = [];
  const triangle = (a: number[], b: number[], c: number[]): Bounds => ({
    min: [0, 1, 2].map((i) => Math.min(a[i]!, b[i]!, c[i]!)),
    max: [0, 1, 2].map((i) => Math.max(a[i]!, b[i]!, c[i]!)),
  });
  // A finely tessellated small patch near the origin...
  const N = 40;
  const patch = (x: number, y: number): number[] => [
    x / N,
    y / N,
    0.02 * Math.sin(x * 0.7) * Math.cos(y * 0.5),
  ];
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      out.push([triangle(patch(i, j), patch(i + 1, j), patch(i, j + 1)), out.length]);
      out.push([triangle(patch(i + 1, j), patch(i + 1, j + 1), patch(i, j + 1)), out.length]);
    }
  }
  // ...inside a coarse large sphere.
  const S = 12;
  const R = 50;
  const sphere = (u: number, v: number): number[] => {
    const theta = (u / S) * Math.PI;
    const phi = (v / S) * 2 * Math.PI;
    return [R * Math.sin(theta) * Math.cos(phi), R * Math.sin(theta) * Math.sin(phi), R * Math.cos(theta)];
  };
  for (let u = 0; u < S; u++) {
    for (let v = 0; v < S; v++) {
      out.push([triangle(sphere(u, v), sphere(u + 1, v), sphere(u, v + 1)), out.length]);
      out.push([triangle(sphere(u + 1, v), sphere(u + 1, v + 1), sphere(u, v + 1)), out.length]);
    }
  }
  const random = seeded(7);
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j]!, out[i]!];
  }
  return out;
}

test("BVH: SAH build traverses fewer nodes than median build on a benchmark mesh", () => {
  const mesh = benchmarkMesh();
  const random = seeded(99);
  const rays: Array<[number[], number[]]> = [];
  for (let index = 0; index < 300; index++) {
    const origin = [(random() - 0.5) * 120, (random() - 0.5) * 120, (random() - 0.5) * 120];
    const target = [random(), random(), (random() - 0.5) * 0.1];
    rays.push([origin, target.map((c, axis) => c - (origin[axis] as number))]);
  }
  for (const leafSize of [1, 4, 8]) {
    const totals = new Map<BVHBuild, number>();
    const answers = new Map<BVHBuild, string>();
    for (const build of ["sah", "median"] as const) {
      const tree = new BVH<number>({ dimensions: 3, build, leafSize });
      tree.build(mesh);
      assert.equal(tree.validate(), true);
      let total = 0;
      const results: number[][] = [];
      for (const [origin, direction] of rays) {
        results.push(tree.raycast(origin, direction).map((hit) => hit.value));
        total += visited(tree);
      }
      totals.set(build, total);
      answers.set(build, JSON.stringify(results));
    }
    assert.equal(answers.get("sah"), answers.get("median"));
    const sah = totals.get("sah") as number;
    const median = totals.get("median") as number;
    assert.ok(sah < median * 0.8, `leafSize=${leafSize}: sah ${sah} vs median ${median}`);
  }
});

test("BVH: serialization round trip and malformed payloads", () => {
  const random = seeded(4242);
  const model = mixedData(random, 3, 80);
  for (const build of BUILDS) {
    const tree = makeTree(model, 3, build, 3);
    tree.delete((model[0] as ModelEntry).bounds, (model[0] as ModelEntry).value);
    const remaining = model.slice(1);
    const json = tree.serialize();
    const copy = BVH.deserialize<string>(json);
    assert.equal(copy.buildMethod, build);
    assert.equal(copy.leafSize, 3);
    assert.equal(copy.dimensions, 3);
    assert.equal(copy.serialize(), json);
    assertQueryParity(copy, remaining, random, 3, `${build} round trip`);
    const fromObject = BVH.deserialize<string>(JSON.parse(json), { build: "median", leafSize: 1 });
    assert.equal(fromObject.buildMethod, "median");
    assert.equal(fromObject.leafSize, 1);
    assert.deepEqual(fromObject.toArray(), tree.toArray());
    assert.throws(() => BVH.deserialize(json, { dimensions: 2 }), TypeError);
    assert.throws(() => BVH.deserialize(json, { leafSize: 0 }), RangeError);
  }

  const good = JSON.parse(makeTree(model.slice(0, 3), 3, "sah", 4).serialize()) as Record<string, unknown>;
  const variants: unknown[] = [
    "not json",
    null,
    { ...good, type: "RTree" },
    { ...good, version: 99 },
    { ...good, dimensions: 0 },
    { ...good, dimensions: "3" },
    { ...good, build: "octree" },
    { ...good, build: undefined },
    { ...good, leafSize: 0 },
    { ...good, leafSize: 1.5 },
    { ...good, entries: "nope" },
    { ...good, entries: [[{ min: [0, 0, 0], max: [1, 1, 1] }]] },
    { ...good, entries: [[{ min: [0, 0], max: [1, 1] }, "x"]] },
    { ...good, entries: [[{ min: [2, 0, 0], max: [1, 1, 1] }, "x"]] },
    { ...good, entries: [[{ min: [0, 0, 0], max: [1, 1, 1] }, null], 5] },
  ];
  for (const variant of variants) {
    assert.throws(() => BVH.deserialize(variant), TypeError, JSON.stringify(variant));
  }
});

test("BVH: validate detects corruption", () => {
  const random = seeded(31337);
  const model = mixedData(random, 2, 50);
  const corruptBox = makeTree(model, 2, "sah", 2);
  const root = internals(corruptBox).root as InternalNode;
  (root.left as InternalNode).bounds = box(
    (root.left as InternalNode).bounds.min.map((c) => c - 1),
    (root.left as InternalNode).bounds.max,
  );
  assert.equal(typeof corruptBox.validate(), "string");

  const corruptSize = makeTree(model, 2, "median", 2);
  internals(corruptSize)._size = 49;
  assert.equal(typeof corruptSize.validate(), "string");

  const corruptLeaf = makeTree(model, 2, "lbvh", 2);
  let node = internals(corruptLeaf).root as InternalNode;
  while (!node.leaf) {
    node = node.left as InternalNode;
  }
  node.entries.push(node.entries[0]!);
  assert.equal(typeof corruptLeaf.validate(), "string");
});

test("BUG: BVH validate accepts records out of insertion order", () => {
  const tree = new BVH<number>({ dimensions: 2, leafSize: 2 });
  tree.build(Array.from({ length: 20 }, (_, index) => [box([index, 0], [index + 1, 1]), index] as [Bounds, number]));
  const records = (tree as unknown as { entries: Array<{ seq: number }> }).entries;
  [records[3], records[4]] = [records[4] as { seq: number }, records[3] as { seq: number }];
  assert.notEqual(tree.validate(), true);
  [records[3], records[4]] = [records[4] as { seq: number }, records[3] as { seq: number }];
  assert.equal(tree.validate(), true);
  (records[4] as { seq: number }).seq = (records[3] as { seq: number }).seq;
  assert.notEqual(tree.validate(), true);
});

test("BUG: BVH median build re-sorts both halves at every node (O(n log² n) build)", () => {
  const random = seeded(2024);
  const n = 4096;
  const entries = Array.from({ length: n }, (_, index) => {
    const x = random() * 1000;
    const y = random() * 1000;
    return [box([x, y], [x + random(), y + random()]), index] as [Bounds, number];
  });
  const original = Array.prototype.sort;
  let sortedElements = 0;
  const counting = function <U>(this: U[], compare?: (a: U, b: U) => number): U[] {
    sortedElements += this.length;
    return original.call(this, compare) as U[];
  };
  for (const leafSize of [1, 4]) {
    const tree = new BVH<number>({ dimensions: 2, build: "median", leafSize });
    sortedElements = 0;
    Array.prototype.sort = counting as typeof Array.prototype.sort;
    try {
      tree.build(entries);
    } finally {
      Array.prototype.sort = original;
    }
    assert.equal(tree.validate(), true);
    // Only leaves sort their (at most leafSize) entries: n elements in total. The old build sorted
    // every half at every level, about n·log2(n / leafSize) elements.
    assert.ok(sortedElements <= n, `leafSize=${leafSize}: sorted ${sortedElements} elements`);
    assert.deepEqual(
      tree.search(box([0, 0], [100, 100])),
      entries.filter(([bounds]) => intersects(bounds, box([0, 0], [100, 100]))).map(([, value]) => value),
    );
  }
});

test("BUG: BVH SAH build reaches linear depth (quadratic build) on geometrically spaced centroids", () => {
  const n = 7000;
  const entries = Array.from(
    { length: n },
    (_, index) => [box([1.1 ** index, index % 7], [1.1 ** index, index % 7]), index] as [Bounds, number],
  );
  for (const leafSize of [1, 4]) {
    const tree = new BVH<number>({ dimensions: 2, build: "sah", leafSize });
    tree.build(entries);
    assert.equal(tree.validate(), true);
    // The old binned SAH peeled a few items off per split: height ≈ n / 30 (241 here).
    assert.ok(tree.height <= 6 * Math.log2(n), `leafSize=${leafSize}: height ${tree.height}`);
    assert.deepEqual(tree.search(box([1.1 ** 100, 0], [1.1 ** 102, 7])), [100, 101, 102]);
  }
});

test("BVH: every build keeps O(log n) height on skewed and duplicate-heavy centroids", () => {
  const n = 5000;
  const datasets: Array<Array<[Bounds, number]>> = [
    Array.from({ length: n }, (_, i) => [box([1.05 ** (i % 6000), 2 ** -(i % 900)], [1.05 ** (i % 6000) + 1, 1]), i]),
    Array.from({ length: n }, (_, i) => [box([i % 3, 0], [(i % 3) + 1, 1]), i]),
  ];
  for (const entries of datasets) {
    for (const build of BUILDS) {
      const tree = new BVH<number>({ dimensions: 2, build, leafSize: 2 });
      tree.build(entries);
      assert.equal(tree.validate(), true);
      // LBVH depth is bounded by the 64 Morton bits plus halving runs of identical codes.
      const bound = build === "lbvh" ? 64 + 2 * Math.log2(n) : 6 * Math.log2(n);
      assert.ok(tree.height <= bound, `${build}: height ${tree.height}`);
    }
  }
});
