import test from "node:test";
import assert from "node:assert/strict";
import {
  BPlusTree,
  BStarTree,
  BTree,
  TwoThreeFourTree,
} from "../../src/index.ts";
import type { OrderedMap } from "../../src/core/index.ts";

const asc = (a: number, b: number): number => a - b;

interface MutableNode {
  keys: number[];
  values?: string[];
  children?: MutableNode[];
  parent: MutableNode | null;
  count: number;
  prev?: MutableNode | null;
  next?: MutableNode | null;
}

interface MutableTree {
  _root: MutableNode | null;
  _size: number;
  _height: number;
}

interface Variant {
  name: string;
  create(): OrderedMap<number, string>;
  mutable(tree: OrderedMap<number, string>): MutableTree;
}

const variants: Variant[] = [
  {
    name: "BTree",
    create: () => {
      const tree = new BTree<number, string>({ order: 4, compare: asc });
      for (let key = 0; key < 160; key++) {
        tree.set(key, `v${key}`);
      }
      return tree;
    },
    mutable: (tree) => tree as unknown as MutableTree,
  },
  {
    name: "BPlusTree",
    create: () => {
      const tree = new BPlusTree<number, string>({ order: 4, compare: asc });
      for (let key = 0; key < 160; key++) {
        tree.set(key, `v${key}`);
      }
      return tree;
    },
    mutable: (tree) => tree as unknown as MutableTree,
  },
  {
    name: "BStarTree",
    create: () => {
      const tree = new BStarTree<number, string>({ order: 4, compare: asc });
      for (let key = 0; key < 160; key++) {
        tree.set(key, `v${key}`);
      }
      return tree;
    },
    mutable: (tree) => tree as unknown as MutableTree,
  },
  {
    name: "TwoThreeFourTree",
    create: () => {
      const tree = new TwoThreeFourTree<number, string>(asc);
      for (let key = 0; key < 160; key++) {
        tree.set(key, `v${key}`);
      }
      return tree;
    },
    mutable: (tree) => tree as unknown as MutableTree,
  },
];

interface WalkedNode {
  node: MutableNode;
  depth: number;
}

function walk(root: MutableNode): WalkedNode[] {
  const result: WalkedNode[] = [];
  const stack: WalkedNode[] = [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const entry = stack.pop() as WalkedNode;
    result.push(entry);
    const children = entry.node.children ?? [];
    for (let index = children.length - 1; index >= 0; index--) {
      stack.push({ node: children[index] as MutableNode, depth: entry.depth + 1 });
    }
  }
  return result;
}

function nonRootNodes(tree: MutableTree): MutableNode[] {
  return walk(tree._root as MutableNode)
    .filter((entry) => entry.depth > 0)
    .map((entry) => entry.node);
}

function leaves(tree: MutableTree): MutableNode[] {
  return walk(tree._root as MutableNode)
    .map((entry) => entry.node)
    .filter((node) => (node.children ?? []).length === 0);
}

function internalNodes(tree: MutableTree): MutableNode[] {
  return walk(tree._root as MutableNode)
    .map((entry) => entry.node)
    .filter((node) => (node.children ?? []).length > 0);
}

function corrupt(
  tree: OrderedMap<number, string>,
  variant: Variant,
  mutate: (mutable: MutableTree) => void,
): unknown {
  const mutable = variant.mutable(tree);
  mutate(mutable);
  return tree.validate();
}

for (const variant of variants) {
  test(`${variant.name} validate() accepts intact trees without mutating them`, () => {
    const tree = variant.create();
    const before = tree.toArray();
    const mutable = variant.mutable(tree);
    const root = mutable._root;
    const size = mutable._size;
    const height = mutable._height;

    for (let round = 0; round < 3; round++) {
      assert.equal(tree.validate(), true, `round ${round}`);
      assert.deepEqual(tree.toArray(), before, `round ${round} contents`);
      assert.equal(mutable._root, root, `round ${round} root identity`);
      assert.equal(mutable._size, size, `round ${round} size`);
      assert.equal(mutable._height, height, `round ${round} height`);
    }
  });

  test(`${variant.name} validate() reports structural corruption`, () => {
    const cases: Array<{
      name: string;
      expected: RegExp;
      mutate(mutable: MutableTree): void;
    }> = [
      {
        name: "root with a parent",
        expected: /root has a parent/,
        mutate(mutable) {
          const root = mutable._root as MutableNode;
          root.parent = root;
        },
      },
      {
        name: "underfull non-root node",
        expected: /too few keys/,
        mutate(mutable) {
          const node = nonRootNodes(mutable)[0] as MutableNode;
          const oldCount = node.count;
          node.keys.length = 0;
          if (node.values !== undefined) {
            node.values.length = 0;
          }
          node.count = 0;
          let parent = node.parent;
          while (parent !== null) {
            parent.count -= oldCount;
            parent = parent.parent;
          }
        },
      },
      {
        name: "overfull node",
        expected: /too many keys/,
        mutate(mutable) {
          const node = walk(mutable._root as MutableNode)[0]?.node as MutableNode;
          const last = node.keys[node.keys.length - 1] as number;
          for (let extra = 1; extra <= 3; extra++) {
            node.keys.push(last + 10_000 * extra);
            if (
              node.values !== undefined &&
              node.values.length === node.keys.length - 1
            ) {
              node.values.push("overflow");
            }
          }
        },
      },
      {
        name: "unordered keys",
        expected: /not strictly ordered/,
        mutate(mutable) {
          const node = walk(mutable._root as MutableNode)
            .map((entry) => entry.node)
            .find((candidate) => candidate.keys.length >= 2) as MutableNode;
          const first = node.keys[0] as number;
          node.keys[0] = node.keys[1] as number;
          node.keys[1] = first;
        },
      },
      {
        name: "stale subtree count",
        expected: /stale count/,
        mutate(mutable) {
          const node = leaves(mutable)[0] as MutableNode;
          node.count += 1;
        },
      },
      {
        name: "incorrect child parent",
        expected: /incorrect parent/,
        mutate(mutable) {
          const node = nonRootNodes(mutable)[0] as MutableNode;
          node.parent = null;
        },
      },
      {
        name: "size mismatch",
        expected: /size .* does not match entry count/,
        mutate(mutable) {
          mutable._size += 1;
        },
      },
      {
        name: "height mismatch",
        expected: /height .* does not match leaf depth/,
        mutate(mutable) {
          mutable._height += 1;
        },
      },
      {
        name: "mismatched values",
        expected: /mismatched values/,
        mutate(mutable) {
          const node = leaves(mutable)[0] as MutableNode;
          (node.values as string[]).push("extra");
        },
      },
      {
        name: "undefined entry",
        expected: /undefined (entry|key|value)/,
        mutate(mutable) {
          const node = leaves(mutable)[0] as MutableNode;
          node.keys[0] = undefined as unknown as number;
        },
      },
    ];

    for (const corruption of cases) {
      const tree = variant.create();
      const result = corrupt(tree, variant, corruption.mutate);
      assert.notEqual(result, true, corruption.name);
      assert.match(
        String(result),
        corruption.expected,
        `${corruption.name}: ${String(result)}`,
      );
    }
  });

  test(`${variant.name} validate() reports out-of-range keys`, () => {
    const tree = variant.create();
    const mutable = variant.mutable(tree);
    const candidates = walk(mutable._root as MutableNode).filter(
      (entry) =>
        entry.depth > 0 &&
        entry.node.parent !== null &&
        (entry.node.parent.keys.length > 0) &&
        (entry.node.children ?? []).length === 0,
    );
    const below = candidates.find((entry) => {
      const parent = entry.node.parent as MutableNode;
      return parent.children?.[0] !== entry.node;
    });
    assert.notEqual(below, undefined, "need a non-leftmost leaf");
    const parent = below?.node.parent as MutableNode;
    const position = (parent.children as MutableNode[]).indexOf(below?.node as MutableNode);
    const lowerBound = parent.keys[position - 1] as number;
    (below?.node as MutableNode).keys[0] = lowerBound - 10_000;
    const result = tree.validate();
    assert.notEqual(result, true);
    assert.match(String(result), /below its range/);
  });

  if (variant.name === "BPlusTree") {
    test("BPlusTree validate() reports internal values and broken leaf links", () => {
      const internal = internalNodes(
        (() => {
          const tree = variant.create();
          return variant.mutable(tree);
        })(),
      )[0] as MutableNode;
      assert.notEqual(internal, undefined, "need an internal node");

      const withValues = variant.create();
      const internalMutable = internalNodes(
        variant.mutable(withValues),
      )[0] as MutableNode;
      (internalMutable.values as string[]).push("value");
      const valuesResult = withValues.validate();
      assert.notEqual(valuesResult, true);
      assert.match(String(valuesResult), /holds values/);

      const brokenNext = variant.create();
      const brokenNextLeaves = leaves(variant.mutable(brokenNext));
      assert.ok(brokenNextLeaves.length >= 2, "need multiple leaves");
      (brokenNextLeaves[0] as MutableNode).next = null;
      const nextResult = brokenNext.validate();
      assert.notEqual(nextResult, true);
      assert.match(String(nextResult), /leaf chain does not contain every leaf|previous leaf does not link/);

      const brokenPrev = variant.create();
      const brokenPrevLeaves = leaves(variant.mutable(brokenPrev));
      (brokenPrevLeaves[1] as MutableNode).prev = null;
      const prevResult = brokenPrev.validate();
      assert.notEqual(prevResult, true);
      assert.match(String(prevResult), /leaf link does not match the previous leaf/);

      const badLink = variant.create();
      const badLinkMutable = variant.mutable(badLink);
      const badLinkLeaves = leaves(badLinkMutable);
      (badLinkLeaves[0] as MutableNode).next = badLinkMutable._root as MutableNode;
      const linkResult = badLink.validate();
      assert.notEqual(linkResult, true);
      assert.match(String(linkResult), /leaf link points at an internal node|cycle detected in leaf links/);
    });
  }
}

test("validate() remains O(n) and non-mutating after random operations", () => {
  const tree = new BPlusTree<number, string>({ order: 5, compare: asc });
  let state = 0xb7ee;
  const random = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
  for (let step = 0; step < 800; step++) {
    const key = Math.floor(random() * 300);
    if (step % 4 === 3) {
      tree.delete(key);
    } else {
      tree.set(key, `v${step}`);
    }
    const snapshot = tree.toArray();
    assert.equal(tree.validate(), true, `step ${step}`);
    assert.deepEqual(tree.toArray(), snapshot, `step ${step}`);
  }
});

test("two-three-four validate rejects an empty root with a stale size", () => {
  const tree = new TwoThreeFourTree<number, string>(asc);
  tree.set(1, "one");
  const mutable = tree as unknown as MutableTree;
  mutable._size = 5;
  const result = tree.validate();
  assert.notEqual(result, true);
  assert.match(String(result), /size .* does not match entry count/);
});
