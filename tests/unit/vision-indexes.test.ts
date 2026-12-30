import test from "node:test";
import assert from "node:assert/strict";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  HNSWIndex,
  IVFPQIndex,
  LinearDescriptorIndex,
  MultiIndexHash,
  RandomizedKdForest,
  VocabularyTree,
} from "../../src/vision/index.ts";
import { UnsupportedError } from "../../src/core/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function makeFloatMatrix(
  count: number,
  dimensions: number,
  seed: number,
): DescriptorMatrix {
  const random = seeded(seed);
  const matrix = new DescriptorMatrix(dimensions);
  for (let row = 0; row < count; row++) {
    const values = new Array<number>(dimensions);
    for (let column = 0; column < dimensions; column++) {
      values[column] = random() * 4 - 2;
    }
    matrix.push(values);
  }
  return matrix;
}

function makeBinarySet(
  count: number,
  bits: number,
  seed: number,
): BinaryDescriptorSet {
  const random = seeded(seed);
  const words = bits / 32;
  const set = new BinaryDescriptorSet(bits);
  for (let row = 0; row < count; row++) {
    const values = new Uint32Array(words);
    for (let word = 0; word < words; word++) {
      let value = 0;
      for (let bit = 0; bit < 32; bit++) {
        if (random() < 0.5) {
          value |= 1 << bit;
        }
      }
      values[word] = value >>> 0;
    }
    set.push(values);
  }
  return set;
}

function linearMatches(
  matrix: DescriptorMatrix,
  query: ArrayLike<number>,
  k: number,
  metric: "l2" | "l2squared" | "cosine" = "l2",
): { index: number; distance: number }[] {
  const results: { index: number; distance: number }[] = [];
  for (let row = 0; row < matrix.size; row++) {
    results.push({ index: row, distance: matrix.distance(row, query, undefined, metric) });
  }
  results.sort((a, b) => a.distance - b.distance || a.index - b.index);
  return results.slice(0, k);
}

function binaryMatches(
  set: BinaryDescriptorSet,
  query: Uint32Array,
  k: number,
): { index: number; distance: number }[] {
  const results: { index: number; distance: number }[] = [];
  for (let row = 0; row < set.size; row++) {
    results.push({ index: row, distance: set.hamming(row, query) });
  }
  results.sort((a, b) => a.distance - b.distance || a.index - b.index);
  return results.slice(0, k);
}

test("LinearDescriptorIndex supports float metrics, build, delete, and serialization", () => {
  const matrix = makeFloatMatrix(12, 4, 123);
  for (const metric of ["l2", "l2squared", "cosine"] as const) {
    const index = new LinearDescriptorIndex<number>({ dimensions: 4, metric });
    index.build(matrix);
    assert.equal(index.size, 12);
    assert.equal(index.exact, true);
    assert.equal(index.metric, metric);
    assert.equal(index.dimensions, 4);
    assert.equal(index.validate(), true);
    const query = matrix.row(3);
    const expected = linearMatches(matrix, query, 3, metric);
    const found = index.knn(query, { k: 3 });
    assert.deepEqual(
      found.map((match) => match.index),
      expected.map((match) => match.index),
    );
    assert.ok(Math.abs(found[0]!.distance) < 1e-5);
    assert.deepEqual(
      index.knnBatch(matrix, { k: 1 }).map((batch) => batch[0]!.index),
      Array.from({ length: 12 }, (_, row) => row),
    );
    const stats = index.stats();
    assert.equal(stats.queries, 13);
    assert.ok(stats.distanceEvaluations > 0);
    index.resetStats();
    assert.deepEqual(index.stats(), { distanceEvaluations: 0, queries: 0 });

    const radius = index.radius(query, 2);
    assert.ok(radius.every((match) => match.distance <= 2));
    assert.equal(index.delete(3), true);
    assert.equal(index.delete(3), false);
    assert.equal(index.delete(999), false);
    assert.equal(index.size, 11);
    assert.ok(index.knn(query, { k: 12 }).every((match) => match.index !== 3));
    assert.ok([...index].every((match) => match.distance === 0 && match.index !== 3));

    const restored = LinearDescriptorIndex.deserialize<number>(index.serialize());
    assert.equal(restored.validate(), true);
    assert.equal(restored.size, 11);
    assert.deepEqual(restored.toArray(), index.toArray());
    assert.equal(restored.delete(3), false);
    assert.deepEqual(
      restored.knn(query, { k: 4 }).map((match) => match.index),
      index.knn(query, { k: 4 }).map((match) => match.index),
    );
  }
  const index = new LinearDescriptorIndex<number>({
    dimensions: 4,
    metric: "l2",
  });
  const first = index.insert([1, 2, 3, 4], 42);
  const second = index.insert([4, 3, 2, 1], 43);
  assert.equal(first, 0);
  assert.equal(second, 1);
  assert.equal(index.toArray()[0]!.value, 42);
  assert.throws(() => index.insert([1, 2], 1), RangeError);
  assert.throws(() => index.insert([1, 2, 3, NaN], 1), TypeError);
  assert.throws(() => index.insert([1, 2, 3, 4], undefined as never), TypeError);
  assert.throws(() => index.knn([1, 2, 3, 4], { k: -1 }), RangeError);
  assert.throws(() => index.knn([1, 2, 3, 4], { k: 1.5 }), TypeError);
  assert.throws(() => new LinearDescriptorIndex({ dimensions: 0 }), RangeError);
  assert.throws(
    () => new LinearDescriptorIndex({ dimensions: 4, metric: "hamming" }),
    RangeError,
  );
  const bad = index as unknown as { _size: number };
  bad._size = 10;
  assert.notEqual(index.validate(), true);
});

test("LinearDescriptorIndex supports binary hamming descriptors", () => {
  const set = makeBinarySet(20, 64, 88);
  const index = new LinearDescriptorIndex<number>({
    dimensions: 64,
    metric: "hamming",
  });
  index.build(set);
  assert.equal(index.size, 20);
  const query = set.row(5);
  const expected = binaryMatches(set, query, 2);
  assert.deepEqual(
    index.knn(query, { k: 2 }).map((match) => match.index),
    expected.map((match) => match.index),
  );
  assert.equal(index.radius(query, expected[0]!.distance).length >= 1, true);
  const inserted = index.insert(new Uint32Array([0, 0]), 99);
  assert.equal(inserted, 20);
  assert.equal(index.delete(5), true);
  const restored = LinearDescriptorIndex.deserialize<number>(index.serialize());
  assert.equal(restored.validate(), true);
  assert.equal(restored.size, 20);
  assert.equal(restored.toArray().at(-1)!.value, 99);
});

test("RandomizedKdForest exact mode matches linear and survives serialization", () => {
  const matrix = makeFloatMatrix(40, 6, 456);
  const values = Array.from({ length: 40 }, (_, index) => index * 10);
  const index = new RandomizedKdForest<number>({
    dimensions: 6,
    trees: 3,
    leafSize: 4,
    topVarianceDims: 3,
    checks: Number.POSITIVE_INFINITY,
    seed: 9,
  });
  index.build(matrix, values);
  assert.equal(index.exact, true);
  assert.equal(index.validate(), true);
  const query = matrix.row(7);
  const expected = linearMatches(matrix, query, 4);
  const found = index.knn(query, { k: 4 });
  assert.deepEqual(
    found.map((match) => match.index),
    expected.map((match) => match.index),
  );
  assert.deepEqual(
    found.map((match) => match.value),
    expected.map((match) => (match.index as number) * 10),
  );
  const exactBudget = new RandomizedKdForest<number>({
    dimensions: 6,
    trees: 2,
    leafSize: 4,
    checks: 2,
    seed: 9,
  });
  exactBudget.build(matrix, values);
  assert.equal(exactBudget.exact, false);
  const viaBudget = exactBudget.knn(query, { k: 4, budget: Number.POSITIVE_INFINITY });
  assert.deepEqual(
    viaBudget.map((match) => match.index),
    expected.map((match) => match.index),
  );
  const approximate = exactBudget.knn(query, { k: 4 });
  assert.ok(approximate.length <= 4);
  assert.ok(approximate.every((match, position) =>
    position === 0 || approximate[position - 1]!.distance <= match.distance));

  const restored = RandomizedKdForest.deserialize<number>(index.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.knn(query, { k: 4 }).map((match) => match.index),
    found.map((match) => match.index),
  );
  assert.equal(index.delete(7), true);
  assert.ok(index.knn(query, { k: 40 }).every((match) => match.index !== 7));
  assert.equal(index.insert([0, 0, 0, 0, 0, 0], 555), 40);
  assert.equal(index.validate(), true);
  assert.ok(index.knn(query, { k: 5, budget: Number.POSITIVE_INFINITY }).length === 5);
  assert.throws(
    () => new RandomizedKdForest({ dimensions: 4, metric: "hamming" } as never),
    TypeError,
  );
  assert.throws(() => new RandomizedKdForest({ dimensions: 0 }), RangeError);
});

test("HNSWIndex builds a valid graph, queries, deletes, and round-trips", () => {
  const matrix = makeFloatMatrix(50, 8, 321);
  const index = new HNSWIndex<number>({
    dimensions: 8,
    M: 4,
    efConstruction: 24,
    efSearch: 16,
    seed: 3,
  });
  index.build(matrix);
  assert.equal(index.size, 50);
  assert.equal(index.validate(), true);
  const query = matrix.row(10);
  const expected = linearMatches(matrix, query, 5);
  const exact = index.knn(query, { k: 5, budget: Number.POSITIVE_INFINITY });
  assert.deepEqual(
    exact.map((match) => match.index),
    expected.map((match) => match.index),
  );
  const found = index.knn(query, { k: 5 });
  assert.ok(found.length > 0 && found.length <= 5);
  for (let position = 1; position < found.length; position++) {
    assert.ok(
      found[position - 1]!.distance < found[position]!.distance ||
        (found[position - 1]!.distance === found[position]!.distance &&
          found[position - 1]!.index < found[position]!.index),
    );
  }
  assert.deepEqual(
    index.knnBatch(matrix, { k: 1, budget: Number.POSITIVE_INFINITY }).map((batch) => batch[0]!.index),
    Array.from({ length: 50 }, (_, row) => row),
  );
  const radius = index.radius(query, 5, { budget: Number.POSITIVE_INFINITY });
  assert.ok(radius.length >= 1 && radius.every((match) => match.distance <= 5));

  const restored = HNSWIndex.deserialize<number>(index.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.knn(query, { k: 5 }).map((match) => ({ ...match })),
    found.map((match) => ({ ...match })),
  );

  assert.equal(index.delete(10), true);
  assert.equal(index.size, 49);
  assert.ok(index.knn(query, { k: 50, budget: Number.POSITIVE_INFINITY }).every((match) => match.index !== 10));
  assert.equal(index.validate(), true);
  const inserted = index.insert([1, 1, 1, 1, 1, 1, 1, 1], 777);
  assert.equal(inserted, 50);
  assert.equal(index.validate(), true);
  assert.ok(index.knn([1, 1, 1, 1, 1, 1, 1, 1], { k: 1 })[0]!.index === 50);

  assert.throws(
    () => new HNSWIndex({ dimensions: 4, M: 1 }),
    RangeError,
  );
  assert.throws(
    () => new HNSWIndex({ dimensions: 4, metric: "hamming" } as never),
    TypeError,
  );
});

test("IVFPQIndex trains, encodes, queries, and round-trips", () => {
  const matrix = makeFloatMatrix(30, 4, 77);
  const index = new IVFPQIndex<number>({
    dimensions: 4,
    nlist: 2,
    subquantizers: 2,
    bits: 2,
    nprobe: 2,
    rerank: Number.POSITIVE_INFINITY,
    trainIterations: 4,
    seed: 5,
  });
  assert.equal(index.exact, true);
  assert.throws(() => index.knn(matrix.row(0)), UnsupportedError);
  index.train(matrix);
  assert.equal(index.trained, true);
  index.build(matrix);
  assert.equal(index.size, 30);
  assert.equal(index.validate(), true);
  const query = matrix.row(12);
  const expected = linearMatches(matrix, query, 4);
  const exact = index.knn(query, { k: 4 });
  assert.deepEqual(
    exact.map((match) => match.index),
    expected.map((match) => match.index),
  );
  assert.ok(Math.abs(exact[0]!.distance) < 1e-5);
  const radius = index.radius(query, 2);
  assert.ok(radius.length >= 1 && radius.every((match) => match.distance <= 2));

  const approximate = new IVFPQIndex<number>({
    dimensions: 4,
    nlist: 2,
    subquantizers: 2,
    bits: 2,
    nprobe: 1,
    rerank: 1,
    trainIterations: 4,
    seed: 5,
  });
  assert.equal(approximate.exact, false);
  approximate.train(matrix);
  approximate.build(matrix);
  const approxResult = approximate.knn(query, { k: 3 });
  assert.ok(approxResult.length > 0 && approxResult.length <= 3);
  const budgetIndex = new IVFPQIndex<number>({
    dimensions: 4,
    nlist: 2,
    subquantizers: 2,
    bits: 2,
    nprobe: 1,
    rerank: Number.POSITIVE_INFINITY,
    trainIterations: 4,
    seed: 5,
  });
  budgetIndex.train(matrix);
  budgetIndex.build(matrix);
  assert.equal(budgetIndex.exact, false);
  const exactViaBudget = budgetIndex.knn(query, {
    k: 3,
    budget: Number.POSITIVE_INFINITY,
  });
  assert.deepEqual(
    exactViaBudget.map((match) => match.index),
    expected.slice(0, 3).map((match) => match.index),
  );

  const restored = IVFPQIndex.deserialize<number>(index.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.knn(query, { k: 4 }).map((match) => match.index),
    exact.map((match) => match.index),
  );
  assert.equal(index.delete(12), true);
  assert.ok(index.knn(query, { k: 30 }).every((match) => match.index !== 12));
  assert.equal(index.validate(), true);
  assert.equal(index.insert([0, 0, 0, 0], 900), 30);
  assert.equal(index.validate(), true);
  assert.equal(index.knn([0, 0, 0, 0], { k: 1 })[0]!.index, 30);
  assert.throws(
    () => new IVFPQIndex({ dimensions: 5, subquantizers: 2 } as never),
    RangeError,
  );
  assert.throws(
    () => new IVFPQIndex({ dimensions: 4, metric: "hamming" } as never),
    TypeError,
  );
  const cosine = new IVFPQIndex<number>({
    dimensions: 4,
    metric: "cosine",
    nlist: 2,
    subquantizers: 2,
    bits: 2,
    nprobe: 2,
    rerank: Number.POSITIVE_INFINITY,
    trainIterations: 2,
    seed: 1,
  });
  cosine.train(matrix);
  cosine.build(matrix);
  assert.equal(cosine.validate(), true);
  assert.deepEqual(
    cosine.knn(matrix.row(0), { k: 3 }).map((match) => match.index),
    linearMatches(matrix, matrix.row(0), 3, "cosine").map((match) => match.index),
  );
  assert.throws(() => index.train(new BinaryDescriptorSet(32) as never), TypeError);
});

test("MultiIndexHash returns exact Hamming neighbours, radii, and round-trips", () => {
  const set = makeBinarySet(40, 64, 2024);
  const index = new MultiIndexHash<number>({ bits: 64, substrings: 4 });
  index.build(set);
  assert.equal(index.size, 40);
  assert.equal(index.exact, true);
  assert.equal(index.bits, 64);
  assert.equal(index.substrings, 4);
  assert.equal(index.validate(), true);
  for (const row of [0, 7, 19, 39]) {
    const query = set.row(row);
    const expected = binaryMatches(set, query, 3);
    const found = index.knn(query, { k: 3 });
    assert.deepEqual(
      found.map((match) => match.index),
      expected.map((match) => match.index),
    );
    assert.equal(found[0]!.index, row);
    assert.equal(found[0]!.distance, 0);
    const radius = index.radius(query, 12);
    const expectedRadius = binaryMatches(set, query, 40).filter(
      (match) => match.distance <= 12,
    );
    assert.deepEqual(
      radius.map((match) => match.index),
      expectedRadius.map((match) => match.index),
    );
  }
  const query = set.row(3);
  const before = index.knn(query, { k: 5 }).map((match) => match.index);
  const restored = MultiIndexHash.deserialize<number>(index.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(
    restored.knn(query, { k: 5 }).map((match) => match.index),
    before,
  );
  assert.equal(index.delete(3), true);
  assert.equal(index.validate(), true);
  assert.ok(index.knn(query, { k: 40 }).every((match) => match.index !== 3));
  const inserted = index.insert(new Uint32Array([0, 0]), 500);
  assert.equal(inserted, 40);
  assert.equal(index.validate(), true);
  assert.equal(index.knn(new Uint32Array([0, 0]), { k: 1 })[0]!.index, 40);
  const automatic = new MultiIndexHash<number>({ bits: 64 });
  automatic.build(set);
  assert.equal(automatic.validate(), true);
  assert.deepEqual(
    automatic.knn(query, { k: 3 }).map((match) => match.index),
    before.slice(0, 3),
  );
  assert.throws(() => new MultiIndexHash({ bits: 31 }), RangeError);
  assert.throws(() => new MultiIndexHash({ bits: 64, substrings: 65 }), RangeError);
});

test("VocabularyTree trains, stores images, scores queries, and round-trips", () => {
  const random = seeded(999);
  const dimensions = 4;
  const training = new DescriptorMatrix(dimensions);
  const centers = [
    [2, 0, 0, 0],
    [-2, 0, 0, 0],
    [0, 2, 0, 0],
    [0, -2, 0, 0],
  ];
  for (let index = 0; index < 60; index++) {
    const center = centers[index % centers.length]!;
    training.push(center.map((value) => value + (random() - 0.5) * 0.2));
  }
  const tree = new VocabularyTree<string>({
    branching: 2,
    depth: 2,
    metric: "l2",
    seed: 7,
  });
  assert.equal(tree.words, 4);
  assert.throws(() => tree.query(training, 1), UnsupportedError);
  assert.throws(() => tree.addImage("x", training), UnsupportedError);
  tree.train(training, { iterations: 5 });
  assert.equal(tree.validate(), true);
  const word = tree.quantize(training.row(0));
  assert.ok(word >= 0 && word < tree.words);
  const imageA = training.select([0, 4, 8, 12]);
  const imageB = training.select([1, 5, 9, 13]);
  const imageC = training.select([2, 6, 10, 14]);
  tree.addImage("a", imageA);
  tree.addImage("b", imageB);
  tree.addImage("c", imageC);
  assert.equal(tree.size, 3);
  assert.deepEqual(tree.toArray(), ["a", "b", "c"]);
  assert.equal(tree.validate(), true);
  const bag = tree.bagOfWords(imageA);
  assert.ok(bag.size >= 1);
  const results = tree.query(imageA, 3);
  assert.equal(results.length, 3);
  assert.equal(results[0]!.id, "a");
  assert.ok(results.every((result, index) =>
    index === 0 || results[index - 1]!.score >= result.score));
  tree.addImage("a", imageC);
  assert.equal(tree.size, 3);
  assert.equal(tree.validate(), true);
  const removed = tree.removeImage("b");
  assert.equal(removed, true);
  assert.equal(tree.removeImage("b"), false);
  assert.equal(tree.size, 2);
  assert.deepEqual(tree.toArray(), ["a", "c"]);
  assert.equal(tree.validate(), true);

  const restored = VocabularyTree.deserialize<string>(tree.serialize());
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.deepEqual(restored.query(imageA, 2), tree.query(imageA, 2));
  assert.equal(restored.quantize(imageA.row(0)), tree.quantize(imageA.row(0)));
  tree.clear();
  assert.equal(tree.size, 0);
  assert.equal(tree.validate(), true);

  const binaryTraining = makeBinarySet(30, 32, 55);
  const binaryTree = new VocabularyTree<number>({
    branching: 2,
    depth: 2,
    metric: "hamming",
    seed: 4,
  });
  binaryTree.train(binaryTraining, { iterations: 3 });
  assert.equal(binaryTree.validate(), true);
  const first = binaryTraining.select([0, 3, 6]);
  const second = binaryTraining.select([1, 4, 7]);
  binaryTree.addImage(1, first);
  binaryTree.addImage(2, second);
  assert.equal(binaryTree.validate(), true);
  const binaryResults = binaryTree.query(first, 2);
  assert.equal(binaryResults.length, 2);
  assert.equal(binaryResults[0]!.id, 1);
  const binaryRestored = VocabularyTree.deserialize<number>(
    binaryTree.serialize(),
  );
  assert.equal(binaryRestored.validate(), true);
  assert.deepEqual(binaryRestored.query(first, 2), binaryResults);
  assert.throws(
    () => new VocabularyTree({ branching: 2, depth: 2, metric: "cosine" } as never),
    TypeError,
  );
  assert.throws(() => new VocabularyTree({ branching: 0, depth: 2 }), RangeError);
});
