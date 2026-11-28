import test from "node:test";
import assert from "node:assert/strict";
import {
  AVLTree,
  BPlusTree,
  BStarTree,
  BTree,
  FingerTreap,
  LevelLinkedTree,
  RandomizedBST,
  RedBlackTree,
  SkipList,
  SplayTree,
  TopDownSplayTree,
  Treap,
  TwoThreeFourTree,
  WeightBalancedTree,
} from "../../src/index.ts";
import type { OrderedMap } from "../../src/core/index.ts";
import {
  runOrderedMapConformance,
} from "./ordered-map-conformance.ts";
import type { OrderedMapFactory } from "./ordered-map-conformance.ts";

const asc = (a: number, b: number): number => a - b;

/**
 * Every Phase 4 ordered-tree implementation. The factories hide constructor and deserialization
 * differences so the shared suite exercises exactly the public `OrderedMap` surface.
 */
export const phase4OrderedMapFactories: OrderedMapFactory[] = [
  {
    name: "AVLTree",
    type: "AVLTree",
    create: () => new AVLTree<number, string>(asc),
    deserialize: (json) => AVLTree.deserialize<number, string>(json, asc),
  },
  {
    name: "RedBlackTree",
    type: "RedBlackTree",
    create: () => new RedBlackTree<number, string>(asc),
    deserialize: (json) => RedBlackTree.deserialize<number, string>(json, asc),
  },
  {
    name: "WeightBalancedTree",
    type: "WeightBalancedTree",
    create: () => new WeightBalancedTree<number, string>(asc),
    deserialize: (json) =>
      WeightBalancedTree.deserialize<number, string>(json, asc),
  },
  {
    name: "SplayTree",
    type: "SplayTree",
    create: () => new SplayTree<number, string>(asc),
    deserialize: (json) => SplayTree.deserialize<number, string>(json, asc),
  },
  {
    name: "TopDownSplayTree",
    type: "TopDownSplayTree",
    create: () => new TopDownSplayTree<number, string>(asc),
    deserialize: (json) =>
      TopDownSplayTree.deserialize<number, string>(json, asc),
  },
  {
    name: "Treap",
    type: "Treap",
    create: (seed) => new Treap<number, string>(asc, { rng: seed }),
    deserialize: (json, seed) =>
      Treap.deserialize<number, string>(json, asc, { rng: seed }),
  },
  {
    name: "RandomizedBST",
    type: "RandomizedBST",
    create: (seed) => new RandomizedBST<number, string>(asc, { rng: seed }),
    deserialize: (json, seed) =>
      RandomizedBST.deserialize<number, string>(json, asc, { rng: seed }),
  },
  {
    name: "SkipList",
    type: "SkipList",
    create: (seed) => new SkipList<number, string>(asc, { rng: seed }),
    deserialize: (json, seed) =>
      SkipList.deserialize<number, string>(json, asc, { rng: seed }),
  },
  {
    name: "LevelLinkedTree",
    type: "LevelLinkedTree",
    create: () => new LevelLinkedTree<number, string>(asc),
    deserialize: (json) =>
      LevelLinkedTree.deserialize<number, string>(json, asc),
  },
  {
    name: "FingerTreap",
    type: "FingerTreap",
    create: (seed) => new FingerTreap<number, string>(asc, { rng: seed }),
    deserialize: (json, seed) =>
      FingerTreap.deserialize<number, string>(json, asc, { rng: seed }),
  },
  {
    name: "BTree",
    type: "BTree",
    create: () => new BTree<number, string>({ order: 5, compare: asc }),
    deserialize: (json) =>
      BTree.deserialize<number, string>(json, { order: 5, compare: asc }),
  },
  {
    name: "BPlusTree",
    type: "BPlusTree",
    create: () => new BPlusTree<number, string>({ order: 5, compare: asc }),
    deserialize: (json) =>
      BPlusTree.deserialize<number, string>(json, { order: 5, compare: asc }),
  },
  {
    name: "BStarTree",
    type: "BStarTree",
    create: () => new BStarTree<number, string>({ order: 5, compare: asc }),
    deserialize: (json) =>
      BStarTree.deserialize<number, string>(json, { order: 5, compare: asc }),
  },
  {
    name: "TwoThreeFourTree",
    type: "TwoThreeFourTree",
    create: () => new TwoThreeFourTree<number, string>(asc),
    deserialize: (json) =>
      TwoThreeFourTree.deserialize<number, string>(json, asc),
  },
];

for (const factory of phase4OrderedMapFactories) {
  runOrderedMapConformance(factory, { steps: 500, keyRange: 100 });
}

test("all Phase 4 ordered maps share the same observable order", () => {
  const sequences = phase4OrderedMapFactories.map((factory) => {
    const map = factory.create(0x51a7);
    for (const key of [9, 1, 5, 3, 7, 2, 8, 6, 4, 0]) {
      map.set(key, `v${key}`);
    }
    for (const key of [2, 7]) {
      map.delete(key);
    }
    return map.toArray();
  });

  const expected = sequences[0] as Array<[number, string]>;
  assert.deepEqual(
    expected.map((entry) => entry[0]),
    [0, 1, 3, 4, 5, 6, 8, 9],
  );
  for (let index = 0; index < sequences.length; index++) {
    assert.deepEqual(
      sequences[index],
      expected,
      phase4OrderedMapFactories[index]?.name,
    );
  }
});

test("Phase 4 ordered maps satisfy the same range contract", () => {
  const ranges = phase4OrderedMapFactories.map((factory) => {
    const map: OrderedMap<number, string> = factory.create(0x51a7);
    for (let key = 0; key < 20; key++) {
      map.set(key, `v${key}`);
    }
    const keys = (lo?: number | undefined, hi?: number | undefined): number[] =>
      [...map.range(lo, hi)].map((entry) => entry[0]);
    return {
      name: factory.name,
      all: keys(),
      middle: keys(5, 10),
      exclusive: [...map.range(5, 10, { lo: "exclusive", hi: "exclusive" })].map(
        (entry) => entry[0],
      ),
      reversed: keys(12, 3),
    };
  });

  for (const range of ranges) {
    assert.deepEqual(
      range.all,
      Array.from({ length: 20 }, (_, index) => index),
      range.name,
    );
    assert.deepEqual(range.middle, [5, 6, 7, 8, 9, 10], range.name);
    assert.deepEqual(range.exclusive, [6, 7, 8, 9], range.name);
    assert.deepEqual(range.reversed, [], range.name);
  }
});
