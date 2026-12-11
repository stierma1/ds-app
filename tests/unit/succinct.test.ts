import test from "node:test";
import assert from "node:assert/strict";

import {
  BalancedParenthesesTree,
  EliasFanoSequence,
  GeneralTree,
  LoudsTree,
  RankSelectBitVector,
  UnsupportedError,
  WaveletMatrix,
  WaveletTree,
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

function bruteRank(bits: readonly number[], index: number, bit: 0 | 1): number {
  let count = 0;
  for (let cursor = 0; cursor < index; cursor++) {
    if (bits[cursor] === bit) {
      count++;
    }
  }
  return count;
}

function bruteSelect(
  bits: readonly number[],
  k: number,
  bit: 0 | 1,
): number | undefined {
  let seen = 0;
  for (let cursor = 0; cursor < bits.length; cursor++) {
    if (bits[cursor] === bit) {
      if (seen === k) {
        return cursor;
      }
      seen++;
    }
  }
  return undefined;
}

test("RankSelectBitVector rank/select match a linear scan", () => {
  const random = seeded(0x26_0001);
  const patterns: number[][] = [];
  const randomPattern = new Array<number>(2000);
  for (let index = 0; index < randomPattern.length; index++) {
    randomPattern[index] = random() < 0.4 ? 1 : 0;
  }
  patterns.push(randomPattern);
  patterns.push(new Array<number>(777).fill(0));
  patterns.push(new Array<number>(513).fill(1));
  const periodic = new Array<number>(1500);
  for (let index = 0; index < periodic.length; index++) {
    periodic[index] = index % 5 === 0 || index % 11 === 0 ? 1 : 0;
  }
  patterns.push(periodic);

  for (const pattern of patterns) {
    const vector = RankSelectBitVector.fromBits(pattern);
    assert.equal(vector.length, pattern.length);
    assert.equal(vector.ones, bruteRank(pattern, pattern.length, 1));
    assert.equal(vector.zeros, bruteRank(pattern, pattern.length, 0));
    for (let index = 0; index < pattern.length; index++) {
      assert.equal(vector.get(index), pattern[index]);
    }
    for (let index = 0; index <= pattern.length; index++) {
      assert.equal(vector.rank(index, 1), bruteRank(pattern, index, 1));
      assert.equal(vector.rank(index, 0), bruteRank(pattern, index, 0));
      assert.equal(vector.rank(index), bruteRank(pattern, index, 1));
    }
    for (const bit of [0, 1] as const) {
      const count = bit === 1 ? vector.ones : vector.zeros;
      for (let k = 0; k <= count + 2; k++) {
        assert.equal(vector.select(k, bit), bruteSelect(pattern, k, bit));
      }
    }
    const restored = RankSelectBitVector.deserialize(vector.serialize());
    assert.deepEqual(restored.toArray(), vector.toArray());
    assert.equal(restored.validate(), true);
  }
});

test("RankSelectBitVector validate detects a corrupted directory", () => {
  const vector = RankSelectBitVector.fromBits([1, 0, 1, 1, 0, 0, 1, 0, 1]);
  const raw = vector as unknown as { _blockRank: Uint16Array };
  raw._blockRank[0] = (raw._blockRank[0] as number) + 7;
  assert.notEqual(vector.validate(), true);
});

test("RankSelectBitVector meets its n + o(n) bit budget at 10^7 bits", () => {
  const length = 10_000_000;
  const words = new Uint32Array(Math.ceil(length / 32));
  let state = 0x1234_5678;
  for (let index = 0; index < words.length; index++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    words[index] = state;
  }
  const vector = RankSelectBitVector.fromWords(words, length);
  assert.equal(vector.validate(), true);
  assert.ok(
    vector.bitSize <= length * 1.5,
    `bitSize ${vector.bitSize} exceeds 1.5n`,
  );
});

test("EliasFanoSequence matches an array model", () => {
  const random = seeded(0x26_0002);
  const sequences: number[][] = [
    [],
    [0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 4, 7, 1000, 1_000_000],
  ];
  const randomSequence: number[] = [];
  let current = 0;
  for (let index = 0; index < 2000; index++) {
    current += randomInt(random, 1, 9);
    randomSequence.push(current);
  }
  sequences.push(randomSequence);

  for (const values of sequences) {
    const sequence = EliasFanoSequence.fromSequence(values);
    assert.equal(sequence.length, values.length);
    assert.deepEqual(sequence.toArray(), values);
    for (let index = 0; index < values.length; index++) {
      assert.equal(sequence.get(index), values[index]);
      assert.equal(sequence.select(index), values[index]);
    }
    assert.equal(sequence.select(values.length), undefined);
    const maximum = values.length === 0 ? 0 : (values[values.length - 1] as number);
    for (let value = 0; value <= maximum + 2; value++) {
      let rank = 0;
      while (rank < values.length && (values[rank] as number) <= value) {
        rank++;
      }
      assert.equal(sequence.rank(value), rank);
      let lower = 0;
      while (lower < values.length && (values[lower] as number) < value) {
        lower++;
      }
      assert.equal(sequence.lowerBound(value), lower);
      assert.equal(
        sequence.predecessor(value),
        rank === 0 ? undefined : values[rank - 1],
      );
      assert.equal(
        sequence.successor(value),
        lower === values.length ? undefined : values[lower],
      );
    }
    const restored = EliasFanoSequence.deserialize(sequence.serialize());
    assert.deepEqual(restored.toArray(), values);
    assert.equal(restored.validate(), true);
  }
});

test("EliasFanoSequence validate detects a corrupted directory", () => {
  const sequence = EliasFanoSequence.fromSequence([1, 5, 9, 100]);
  const raw = sequence as unknown as {
    _high: { _blockRank: Uint16Array };
  };
  raw._high._blockRank[0] = (raw._high._blockRank[0] as number) + 1;
  assert.notEqual(sequence.validate(), true);
});

function bruteAccess(sequence: readonly number[], index: number): number {
  return sequence[index] as number;
}

function bruteWaveletRank(
  sequence: readonly number[],
  symbol: number,
  index: number,
): number {
  let count = 0;
  for (let cursor = 0; cursor < index; cursor++) {
    if (sequence[cursor] === symbol) {
      count++;
    }
  }
  return count;
}

function bruteWaveletSelect(
  sequence: readonly number[],
  symbol: number,
  k: number,
): number | undefined {
  let seen = 0;
  for (let cursor = 0; cursor < sequence.length; cursor++) {
    if (sequence[cursor] === symbol) {
      if (seen === k) {
        return cursor;
      }
      seen++;
    }
  }
  return undefined;
}

function bruteQuantile(
  sequence: readonly number[],
  lo: number,
  hi: number,
  k: number,
): number {
  const slice = sequence.slice(lo, hi).sort((a, b) => a - b);
  return slice[k] as number;
}

function bruteRangeCount(
  sequence: readonly number[],
  lo: number,
  hi: number,
  minSymbol: number,
  maxSymbol: number,
): number {
  let count = 0;
  for (let cursor = lo; cursor < hi; cursor++) {
    const value = sequence[cursor] as number;
    if (value >= minSymbol && value <= maxSymbol) {
      count++;
    }
  }
  return count;
}

test("WaveletTree and WaveletMatrix match brute force", () => {
  const random = seeded(0x26_0003);
  const cases: Array<{ sequence: number[]; alphabetSize: number }> = [];
  const binary = new Array<number>(600);
  for (let index = 0; index < binary.length; index++) {
    binary[index] = randomInt(random, 0, 1);
  }
  cases.push({ sequence: binary, alphabetSize: 2 });
  const bytes = new Array<number>(700);
  for (let index = 0; index < bytes.length; index++) {
    bytes[index] = randomInt(random, 0, 255);
  }
  cases.push({ sequence: bytes, alphabetSize: 256 });
  const large = new Array<number>(500);
  for (let index = 0; index < large.length; index++) {
    large[index] = randomInt(random, 0, 99_999);
  }
  cases.push({ sequence: large, alphabetSize: 100_000 });
  cases.push({ sequence: [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5], alphabetSize: 10 });

  const constructors = [
    ["WaveletTree", WaveletTree] as const,
    ["WaveletMatrix", WaveletMatrix] as const,
  ];

  for (const { sequence, alphabetSize } of cases) {
    for (const [name, Constructor] of constructors) {
      const wavelets = Constructor.fromSequence(sequence, alphabetSize);
      assert.equal(wavelets.length, sequence.length, name);
      assert.equal(wavelets.alphabetSize, alphabetSize, name);
      assert.equal(wavelets.validate(), true, name);
      for (let index = 0; index < sequence.length; index++) {
        assert.equal(wavelets.access(index), bruteAccess(sequence, index), name);
      }
      const symbols = Array.from(new Set(sequence));
      for (const symbol of symbols) {
        for (let index = 0; index <= sequence.length; index += 7) {
          assert.equal(
            wavelets.rank(symbol, index),
            bruteWaveletRank(sequence, symbol, index),
            name,
          );
        }
        const total = bruteWaveletRank(sequence, symbol, sequence.length);
        for (let k = 0; k <= total + 1; k++) {
          assert.equal(
            wavelets.select(symbol, k),
            bruteWaveletSelect(sequence, symbol, k),
            name,
          );
        }
      }
      assert.equal(wavelets.rank(-1, sequence.length), 0, name);
      assert.equal(wavelets.rank(alphabetSize, sequence.length), 0, name);
      assert.equal(wavelets.select(-1, 0), undefined, name);
      assert.equal(wavelets.select(alphabetSize, 0), undefined, name);

      for (let trial = 0; trial < 150; trial++) {
        const lo = randomInt(random, 0, sequence.length - 1);
        const hi = randomInt(random, lo + 1, sequence.length);
        const k = randomInt(random, 0, hi - lo - 1);
        assert.equal(
          wavelets.quantile(lo, hi, k),
          bruteQuantile(sequence, lo, hi, k),
          name,
        );
        const minSymbol = randomInt(random, -2, alphabetSize + 1);
        const maxSymbol = randomInt(random, -2, alphabetSize + 1);
        assert.equal(
          wavelets.rangeCount(lo, hi, minSymbol, maxSymbol),
          bruteRangeCount(sequence, lo, hi, minSymbol, maxSymbol),
          name,
        );
      }
      const restored = Constructor.deserialize(wavelets.serialize());
      assert.equal(restored.validate(), true, name);
      for (let index = 0; index < sequence.length; index++) {
        assert.equal(restored.access(index), sequence[index], name);
      }
    }
  }
});

test("Wavelet structures handle the empty sequence", () => {
  const tree = WaveletTree.fromSequence([], 4);
  const matrix = WaveletMatrix.fromSequence([], 4);
  for (const wavelet of [tree, matrix]) {
    assert.equal(wavelet.length, 0);
    assert.equal(wavelet.rank(0, 0), 0);
    assert.equal(wavelet.select(0, 0), undefined);
    assert.equal(wavelet.rangeCount(0, 0, 0, 3), 0);
    assert.equal(wavelet.validate(), true);
    assert.throws(() => wavelet.access(0), RangeError);
    assert.throws(() => wavelet.quantile(0, 0, 0), RangeError);
  }
});

interface ReferenceTree {
  size: number;
  parent: number[];
  children: number[][];
  depth: number[];
  subtree: number[];
}

function referenceTree(
  children: number[][],
  root: number,
  order: number[],
): ReferenceTree {
  const size = children.length;
  const id = new Map<number, number>();
  for (let index = 0; index < order.length; index++) {
    id.set(order[index] as number, index);
  }
  const mappedChildren: number[][] = new Array(size);
  for (let index = 0; index < size; index++) {
    mappedChildren[index] = [];
  }
  for (let index = 0; index < order.length; index++) {
    const node = order[index] as number;
    for (const child of children[node] as number[]) {
      mappedChildren[index]?.push(id.get(child) as number);
    }
  }
  const parent = new Array<number>(size).fill(-1);
  const depth = new Array<number>(size).fill(0);
  for (let index = 0; index < size; index++) {
    for (const child of mappedChildren[index] as number[]) {
      parent[child] = index;
    }
  }
  for (let index = 0; index < size; index++) {
    if (index !== 0) {
      depth[index] = (depth[parent[index] as number] as number) + 1;
    }
  }
  const subtree = new Array<number>(size).fill(1);
  for (let index = size - 1; index > 0; index--) {
    subtree[parent[index] as number] = (subtree[parent[index] as number] as number) + (subtree[index] as number);
  }
  assert.equal(root, root);
  return { size, parent, children: mappedChildren, depth, subtree };
}

function preorder(children: number[][], root: number): number[] {
  const order: number[] = [];
  const stack = [root];
  while (stack.length > 0) {
    const node = stack.pop() as number;
    order.push(node);
    const list = children[node] as number[];
    for (let index = list.length - 1; index >= 0; index--) {
      stack.push(list[index] as number);
    }
  }
  return order;
}

function levelOrder(children: number[][], root: number): number[] {
  const order = [root];
  for (let cursor = 0; cursor < order.length; cursor++) {
    for (const child of children[order[cursor] as number] as number[]) {
      order.push(child);
    }
  }
  return order;
}

function childrenOf(parents: readonly number[]): number[][] {
  const children: number[][] = parents.map(() => []);
  for (let node = 0; node < parents.length; node++) {
    const parent = parents[node] as number;
    if (parent >= 0) {
      (children[parent] as number[]).push(node);
    }
  }
  return children;
}

function referenceLca(reference: ReferenceTree, a: number, b: number): number {
  const ancestors = new Set<number>();
  let current = a;
  while (current !== -1) {
    ancestors.add(current);
    current = reference.parent[current] as number;
  }
  current = b;
  while (!ancestors.has(current)) {
    current = reference.parent[current] as number;
  }
  return current;
}

function assertTreeNavigation(
  tree: BalancedParenthesesTree | LoudsTree,
  reference: ReferenceTree,
  supportsSubtree: boolean,
): void {
  assert.equal(tree.size, reference.size);
  assert.equal(tree.root, 0);
  assert.equal(tree.validate(), true);
  for (let node = 0; node < reference.size; node++) {
    assert.equal(tree.parent(node), reference.parent[node] === -1 ? undefined : reference.parent[node]);
    assert.equal(tree.firstChild(node), reference.children[node]?.[0]);
    assert.equal(tree.degree(node), (reference.children[node] as number[]).length);
    assert.equal(tree.depth(node), reference.depth[node]);
    const siblings = reference.children[reference.parent[node] as number] ?? [];
    const offset = siblings.indexOf(node);
    assert.equal(
      tree.nextSibling(node),
      offset >= 0 && offset + 1 < siblings.length ? siblings[offset + 1] : undefined,
    );
    if (supportsSubtree) {
      assert.equal(tree.subtreeSize(node), reference.subtree[node]);
    }
  }
  if (supportsSubtree) {
    const braces = tree as BalancedParenthesesTree;
    for (let a = 0; a < reference.size; a++) {
      for (let b = 0; b < reference.size; b++) {
        assert.equal(braces.lca(a, b), referenceLca(reference, a, b));
      }
    }
  }
}

function treeShapes(): Array<{ name: string; parents: number[] }> {
  const random = seeded(0x26_0004);
  const shapes: Array<{ name: string; parents: number[] }> = [
    { name: "single", parents: [-1] },
    { name: "star", parents: [-1, ...new Array<number>(80).fill(0)] },
    { name: "path", parents: Array.from({ length: 80 }, (_, index) => index === 0 ? -1 : index - 1) },
    { name: "empty", parents: [] },
  ];
  for (const size of [2, 3, 17, 50, 120]) {
    const parents = new Array<number>(size);
    parents[0] = -1;
    for (let node = 1; node < size; node++) {
      parents[node] = randomInt(random, 0, node - 1);
    }
    shapes.push({ name: `random-${size}`, parents });
  }
  return shapes;
}

test("BalancedParenthesesTree matches a pointer-based reference tree", () => {
  for (const shape of treeShapes()) {
    if (shape.parents.length === 0) {
      const tree = BalancedParenthesesTree.fromParentArray(shape.parents);
      assert.equal(tree.size, 0);
      assert.equal(tree.validate(), true);
      continue;
    }
    const children = childrenOf(shape.parents);
    const order = preorder(children, 0);
    const reference = referenceTree(children, 0, order);
    const tree = BalancedParenthesesTree.fromParentArray(shape.parents);
    assertTreeNavigation(tree, reference, true);
    const restored = BalancedParenthesesTree.deserialize(tree.serialize());
    assertTreeNavigation(restored, reference, true);
  }
});

test("LoudsTree matches a level-order reference tree", () => {
  for (const shape of treeShapes()) {
    if (shape.parents.length === 0) {
      const tree = LoudsTree.fromParentArray(shape.parents);
      assert.equal(tree.size, 0);
      assert.equal(tree.validate(), true);
      continue;
    }
    const children = childrenOf(shape.parents);
    const order = levelOrder(children, 0);
    const reference = referenceTree(children, 0, order);
    const tree = LoudsTree.fromParentArray(shape.parents);
    assertTreeNavigation(tree, reference, false);
    assert.throws(() => tree.subtreeSize(0), UnsupportedError);
    assert.throws(() => tree.lca(0, 0), UnsupportedError);
    const restored = LoudsTree.deserialize(tree.serialize());
    assertTreeNavigation(restored, reference, false);
    assert.deepEqual(restored.toParentArray(), [ -1, ...reference.parent.slice(1) ]);
  }
});

test("succinct trees can be built from a Part 2 GeneralTree", () => {
  const tree = new GeneralTree<number>(null);
  const root = tree.addChild(null, 0);
  const a = tree.addChild(root, 1);
  tree.addChild(root, 2);
  const c = tree.addChild(a, 3);
  tree.addChild(a, 4);
  tree.addChild(c, 5);
  const braces = BalancedParenthesesTree.fromGeneralTree(tree);
  const louds = LoudsTree.fromGeneralTree(tree);
  assert.equal(braces.size, 6);
  assert.equal(louds.size, 6);
  assert.equal(braces.validate(), true);
  assert.equal(louds.validate(), true);
  assert.equal(braces.firstChild(0), 1);
  assert.equal(braces.nextSibling(1), 5);
  assert.equal(braces.parent(2), 1);
  assert.equal(louds.parent(2), 0);
  assert.equal(louds.firstChild(0), 1);
  assert.equal(louds.nextSibling(1), 2);
  assert.equal(braces.lca(2, 5), 0);
  assert.equal(braces.subtreeSize(1), 4);
});

test("succinct tree validate detects corruption", () => {
  const braces = BalancedParenthesesTree.fromParentArray([-1, 0, 0, 1]);
  const bracesRaw = braces as unknown as {
    _bits: { _words: Uint32Array };
  };
  bracesRaw._bits._words[0] = (bracesRaw._bits._words[0] as number) ^ 1;
  assert.notEqual(braces.validate(), true);

  const louds = LoudsTree.fromParentArray([-1, 0, 0, 1]);
  const loudsRaw = louds as unknown as {
    _bits: { _words: Uint32Array };
  };
  loudsRaw._bits._words[0] = (loudsRaw._bits._words[0] as number) ^ 1;
  assert.notEqual(louds.validate(), true);
});

test("succinct tree bit sizes stay linear", () => {
  const random = seeded(0x26_0005);
  const size = 10_000;
  const parents = new Array<number>(size);
  parents[0] = -1;
  for (let node = 1; node < size; node++) {
    parents[node] = randomInt(random, 0, node - 1);
  }
  const braces = BalancedParenthesesTree.fromParentArray(parents);
  const louds = LoudsTree.fromParentArray(parents);
  assert.ok(braces.bitSize <= size * 6, `BP bitSize ${braces.bitSize}`);
  assert.ok(louds.bitSize <= size * 4, `LOUDS bitSize ${louds.bitSize}`);
});

function serialized(type: string, payload: Record<string, unknown>): string {
  return JSON.stringify({ type, version: 1, ...payload });
}

test("BUG: RankSelectBitVector select does not scan the gap between sparse samples", () => {
  const length = 1 << 23;
  const words = new Uint32Array(length / 32);
  words[0] = 1;
  words[words.length - 1] = 0x8000_0000;
  const vector = RankSelectBitVector.fromWords(words, length);
  const start = performance.now();
  for (let trial = 0; trial < 2000; trial++) {
    assert.equal(vector.select(1), length - 1);
  }
  const elapsed = performance.now() - start;
  assert.ok(elapsed < 250, `2000 sparse selects took ${elapsed.toFixed(0)} ms`);
});

test("BUG: RankSelectBitVector bitSize is n + o(n) (directory under n/8)", () => {
  const length = 10_000_000;
  const words = new Uint32Array(Math.ceil(length / 32));
  let state = 0x2026_0026;
  for (let index = 0; index < words.length; index++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    words[index] = state;
  }
  const vector = RankSelectBitVector.fromWords(words, length);
  assert.ok(
    vector.bitSize <= length + length / 8,
    `bitSize ${vector.bitSize} exceeds n + n/8`,
  );
});

test("BUG: RankSelectBitVector.deserialize rejects malformed payloads with TypeError", () => {
  const bad: Array<Record<string, unknown>> = [
    { length: -1, words: [] },
    { length: 64, words: [1] },
    { length: 1, words: [1, 2] },
    { length: 1, words: [3] },
    { length: 32, words: [2 ** 40 + 1] },
    { length: 32, words: [-1] },
  ];
  for (const payload of bad) {
    assert.throws(
      () => RankSelectBitVector.deserialize(serialized("RankSelectBitVector", payload)),
      TypeError,
      JSON.stringify(payload),
    );
  }
});

test("BUG: RankSelectBitVector rank/select reject a bit other than 0 or 1", () => {
  const vector = RankSelectBitVector.fromBits([1, 0, 1]);
  assert.throws(() => vector.rank(1, 2 as 0), TypeError);
  assert.throws(() => vector.select(0, 5 as 0), TypeError);
});

test("BUG: succinct deserializers throw TypeError for invalid payloads", () => {
  const cases: Array<[string, () => unknown]> = [
    ["EliasFano decreasing", () =>
      EliasFanoSequence.deserialize(serialized("EliasFanoSequence", { universe: 10, values: [3, 2] }))],
    ["EliasFano universe", () =>
      EliasFanoSequence.deserialize(serialized("EliasFanoSequence", { universe: 2, values: [3] }))],
    ["WaveletTree symbol", () =>
      WaveletTree.deserialize(serialized("WaveletTree", { alphabetSize: 3, values: [5] }))],
    ["WaveletMatrix alphabet", () =>
      WaveletMatrix.deserialize(serialized("WaveletMatrix", { alphabetSize: 0, values: [] }))],
    ["BP unbalanced", () =>
      BalancedParenthesesTree.deserialize(serialized("BalancedParenthesesTree", { bits: [1, 1] }))],
    ["BP odd", () =>
      BalancedParenthesesTree.deserialize(serialized("BalancedParenthesesTree", { bits: [1, 0, 1] }))],
    ["LOUDS counts", () =>
      LoudsTree.deserialize(serialized("LoudsTree", { bits: [1, 1, 0] }))],
    ["LOUDS order", () =>
      LoudsTree.deserialize(serialized("LoudsTree", { bits: [0, 1, 0] }))],
  ];
  for (const [name, run] of cases) {
    assert.throws(run, TypeError, name);
  }
});

test("BUG: wavelet builders reject non-integer and wrapped symbols instead of truncating", () => {
  for (const Constructor of [WaveletTree, WaveletMatrix]) {
    assert.throws(() => Constructor.fromSequence([1.5], 3), TypeError, Constructor.name);
    assert.throws(() => Constructor.fromSequence([2 ** 32 + 1], 3), RangeError, Constructor.name);
    assert.throws(() => Constructor.fromSequence([-(2 ** 32)], 3), RangeError, Constructor.name);
    assert.throws(() => Constructor.fromSequence(new Set([1.5]), 3), TypeError, Constructor.name);
  }
});

test("BUG: wavelet structures support symbols up to 2^32 - 1 and reject larger alphabets", () => {
  const top = 2 ** 32 - 1;
  const sequence = [top, 0, 2 ** 31, top - 1, 2 ** 31 + 7, top];
  for (const Constructor of [WaveletTree, WaveletMatrix]) {
    const wavelet = Constructor.fromSequence(sequence, 2 ** 32);
    assert.deepEqual(wavelet.toArray(), sequence, Constructor.name);
    assert.equal(wavelet.rank(top, sequence.length), 2, Constructor.name);
    assert.equal(wavelet.select(top, 1), 5, Constructor.name);
    assert.equal(wavelet.quantile(0, 6, 5), top, Constructor.name);
    assert.equal(wavelet.quantile(0, 6, 1), 2 ** 31, Constructor.name);
    assert.equal(wavelet.rangeCount(0, 6, 2 ** 31, top - 1), 3, Constructor.name);
    assert.equal(wavelet.validate(), true, Constructor.name);
    assert.throws(() => Constructor.fromSequence([5], 2 ** 40), RangeError, Constructor.name);
  }
});

test("BUG: WaveletMatrix build time and space do not depend on the alphabet size", () => {
  const start = performance.now();
  const matrix = WaveletMatrix.fromSequence([1, 2, 3, 2 ** 26 - 1], 2 ** 26);
  const elapsed = performance.now() - start;
  assert.ok(elapsed < 200, `build took ${elapsed.toFixed(0)} ms`);
  assert.ok(matrix.bitSize < 10_000, `bitSize ${matrix.bitSize}`);
  assert.equal(matrix.validate(), true);
  assert.equal(matrix.select(2 ** 26 - 1, 0), 3);
});

test("BUG: wavelet bitSize stays n log σ + o(n log σ) for large sparse alphabets", () => {
  const length = 20_000;
  const alphabetSize = 1 << 20;
  const random = seeded(0x26_0006);
  const sequence = Array.from({ length }, () => randomInt(random, 0, alphabetSize - 1));
  for (const Constructor of [WaveletTree, WaveletMatrix]) {
    const wavelet = Constructor.fromSequence(sequence, alphabetSize);
    const budget = length * 20;
    assert.ok(
      wavelet.bitSize <= budget * 1.25,
      `${Constructor.name} bitSize ${wavelet.bitSize} vs n log σ = ${budget}`,
    );
  }
});

test("BUG: EliasFanoSequence bitSize is m log(U/m) + 2m + o(m)", () => {
  const count = 100_000;
  for (const gap of [1, 2, 10, 1000, 1500]) {
    const values = Array.from({ length: count }, (_, index) => index * gap + 1);
    const sequence = EliasFanoSequence.fromSequence(values);
    const budget = count * Math.log2(sequence.universe / count) + 2 * count;
    assert.ok(
      sequence.bitSize <= budget + count / 4,
      `gap ${gap}: bitSize ${sequence.bitSize} vs ${budget.toFixed(0)}`,
    );
  }
});

test("BUG: BalancedParenthesesTree rejects a forest of parentheses", () => {
  assert.throws(() => BalancedParenthesesTree.fromBits([1, 1, 0, 0, 1, 0]), RangeError);
  assert.throws(() => BalancedParenthesesTree.fromBits([1, 0, 1, 0]), RangeError);
  const tree = BalancedParenthesesTree.fromBits([1, 1, 0, 1, 0, 0]);
  assert.equal(tree.validate(), true);
});

test("BUG: succinct trees use 2n + o(n) bits", () => {
  const random = seeded(0x26_0008);
  const size = 100_000;
  const parents = new Array<number>(size);
  parents[0] = -1;
  for (let node = 1; node < size; node++) {
    parents[node] = randomInt(random, 0, node - 1);
  }
  const star = Array.from({ length: size }, (_, index) => index === 0 ? -1 : 0);
  for (const shape of [parents, star]) {
    const braces = BalancedParenthesesTree.fromParentArray(shape);
    const louds = LoudsTree.fromParentArray(shape);
    assert.ok(braces.bitSize <= size * 2.5, `BP bitSize ${braces.bitSize}`);
    assert.ok(louds.bitSize <= size * 2.25, `LOUDS bitSize ${louds.bitSize}`);
  }
});

test("wavelet and balanced-parentheses validate detect corrupted directories", () => {
  const sequence = [5, 0, 3, 3, 1, 6, 2, 4, 0, 6];
  const tree = WaveletTree.fromSequence(sequence, 7);
  const treeRaw = tree as unknown as { _levels: RankSelectBitVector[] };
  assert.equal(tree.validate(), true);
  // Symbol 0 is the leaf [0, 1) at depth 2, so its positions on level 2 must hold 0
  // bits; an otherwise consistent all-ones level breaks that layout.
  treeRaw._levels[2] = RankSelectBitVector.fromBits(new Array<number>(sequence.length).fill(1));
  assert.notEqual(tree.validate(), true);

  const matrix = WaveletMatrix.fromSequence(sequence, 7);
  const matrixRaw = matrix as unknown as { _zeros: Uint32Array };
  matrixRaw._zeros[1] = (matrixRaw._zeros[1] as number) + 1;
  assert.notEqual(matrix.validate(), true);

  const parents = Array.from({ length: 3000 }, (_, index) => index - 1);
  const braces = BalancedParenthesesTree.fromParentArray(parents);
  const bracesRaw = braces as unknown as { _treeMin: Int32Array };
  bracesRaw._treeMin[bracesRaw._treeMin.length - 1] = -5;
  assert.notEqual(braces.validate(), true);
});
