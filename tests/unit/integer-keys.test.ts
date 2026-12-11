import test from "node:test";
import assert from "node:assert/strict";

import {
  ConcurrentModificationError,
  FusionTree,
  IntegerPriorityQueue,
  UnsupportedError,
  VanEmdeBoasTree,
  XFastTrie,
  YFastTrie,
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

function sortedKeys(model: ReadonlyMap<number, string>): number[] {
  return [...model.keys()].sort((a, b) => a - b);
}

function expectedPredecessor(keys: readonly number[], key: number): number | undefined {
  let result: number | undefined;
  for (const candidate of keys) {
    if (candidate < key) {
      result = candidate;
    } else {
      break;
    }
  }
  return result;
}

function expectedSuccessor(keys: readonly number[], key: number): number | undefined {
  for (const candidate of keys) {
    if (candidate > key) {
      return candidate;
    }
  }
  return undefined;
}

const mapTypes = [
  ["VanEmdeBoasTree", VanEmdeBoasTree],
  ["XFastTrie", XFastTrie],
  ["YFastTrie", YFastTrie],
] as const;

for (const [name, MapType] of mapTypes) {
  test(`${name} differential-tests against a sorted model`, () => {
    const map = new MapType<string>({ bits: 8 });
    const model = new Map<number, string>();
    const random = seeded(0x27_0001);

    for (let step = 0; step < 1200; step++) {
      const key = randomInt(random, 0, 255);
      const choice = random();
      if (choice < 0.5) {
        const value = `v${step}`;
        map.set(key, value);
        model.set(key, value);
      } else if (choice < 0.72) {
        assert.equal(map.delete(key), model.delete(key), `delete(${key})`);
      } else if (choice < 0.82) {
        assert.equal(map.get(key), model.get(key), `get(${key})`);
        assert.equal(map.has(key), model.has(key), `has(${key})`);
      } else {
        const keys = sortedKeys(model);
        assert.deepEqual(
          map.predecessor(key),
          expectedPredecessor(keys, key) === undefined
            ? undefined
            : [expectedPredecessor(keys, key), model.get(expectedPredecessor(keys, key) as number)],
          `predecessor(${key})`,
        );
        assert.deepEqual(
          map.successor(key),
          expectedSuccessor(keys, key) === undefined
            ? undefined
            : [expectedSuccessor(keys, key), model.get(expectedSuccessor(keys, key) as number)],
          `successor(${key})`,
        );
      }

      assert.equal(map.size, model.size);
      if (step % 25 === 0) {
        assert.equal(map.validate(), true, `validate at step ${step}`);
        const keys = sortedKeys(model);
        assert.deepEqual(
          map.toArray().map(([entryKey]) => entryKey),
          keys,
          `ordered keys at step ${step}`,
        );
        assert.deepEqual(
          map.min(),
          keys.length === 0 ? undefined : [keys[0], model.get(keys[0] as number)],
        );
        assert.deepEqual(
          map.max(),
          keys.length === 0
            ? undefined
            : [keys[keys.length - 1], model.get(keys[keys.length - 1] as number)],
        );
      }
    }
    assert.equal(map.validate(), true);
  });

  test(`${name} handles universe boundaries and rejects invalid keys`, () => {
    const map = new MapType<string>({ bits: 32 });
    map.set(0, "zero");
    map.set(0xffff_ffff, "max");
    assert.deepEqual(map.min(), [0, "zero"]);
    assert.deepEqual(map.max(), [0xffff_ffff, "max"]);
    assert.equal(map.predecessor(0), undefined);
    assert.equal(map.successor(0xffff_ffff), undefined);
    assert.deepEqual(map.predecessor(0xffff_ffff), [0, "zero"]);
    assert.deepEqual(map.successor(0), [0xffff_ffff, "max"]);
    assert.equal(map.validate(), true);

    assert.throws(() => map.set(-1, "x"), RangeError);
    assert.throws(() => map.set(0x1_0000_0000, "x"), RangeError);
    assert.throws(() => map.set(1.5, "x"), RangeError);
    assert.throws(() => map.get(-1), RangeError);
    assert.throws(() => map.has(0x1_0000_0000), RangeError);
    assert.throws(() => map.delete(0.5), RangeError);
    assert.throws(() => map.predecessor(-1), RangeError);
    assert.throws(() => map.successor(0x1_0000_0000), RangeError);
    assert.throws(() => map.range(-1), RangeError);
    assert.throws(() => map.range(0, 0x1_0000_0000), RangeError);
  });

  test(`${name} rejects order statistics and validates range options`, () => {
    const map = new MapType<string>({ bits: 8 });
    assert.throws(() => map.at(0), UnsupportedError);
    assert.throws(() => map.indexOf(0), UnsupportedError);
    assert.throws(() => map.range(1, 2, { lo: "bad" as never }), TypeError);
    assert.throws(() => map.range(1, 2, { hi: "bad" as never }), TypeError);
  });

  test(`${name} supports inclusive and exclusive ranges`, () => {
    const map = new MapType<string>({ bits: 8 });
    for (const key of [0, 2, 5, 7, 9, 255]) {
      map.set(key, `v${key}`);
    }
    assert.deepEqual(
      [...map.range(2, 7)].map(([key]) => key),
      [2, 5, 7],
    );
    assert.deepEqual(
      [...map.range(2, 7, { lo: "exclusive", hi: "exclusive" })].map(([key]) => key),
      [5],
    );
    assert.deepEqual(
      [...map.range(9, 2)].map(([key]) => key),
      [],
    );
    assert.deepEqual(
      [...map.range(undefined, 5)].map(([key]) => key),
      [0, 2, 5],
    );
  });

  test(`${name} serializes and deserializes`, () => {
    const map = new MapType<string>({ bits: 16 });
    for (const [key, value] of [[0, "zero"], [5, "five"], [300, "three hundred"], [65535, "max"]] as const) {
      map.set(key, value);
    }
    const json = map.serialize();
    const record = JSON.parse(json) as { type: unknown; version: unknown };
    assert.equal(record.type, name);
    assert.equal(record.version, 1);
    const restored = MapType.deserialize<string>(json);
    assert.deepEqual(restored.toArray(), map.toArray());
    assert.equal(restored.validate(), true);
    assert.deepEqual(restored.bits, 16);
    assert.throws(
      () => MapType.deserialize<unknown>({
        type: name,
        version: 1,
        bits: 8,
        entries: [[5, "a"], [3, "b"]],
      }),
      TypeError,
    );
    assert.throws(
      () => MapType.deserialize<unknown>({
        type: name,
        version: 1,
        bits: 8,
        entries: [[256, "a"]],
      }),
      TypeError,
    );
    assert.throws(
      () => MapType.deserialize<unknown>({
        type: name,
        version: 1,
        bits: 8,
        entries: [[1, undefined]],
      }),
      TypeError,
    );
  });

  test(`${name} rejects invalid constructor options`, () => {
    assert.throws(() => new MapType<string>({ bits: 0 }), RangeError);
    assert.throws(() => new MapType<string>({ bits: 33 }), RangeError);
    assert.throws(() => new MapType<string>({ bits: 1.5 }), TypeError);
    assert.throws(() => new MapType<string>({ bits: 8, rng: "bad" as never }), TypeError);
  });
}


test("integer maps clear and invalidate live iterators", () => {
  const map = new VanEmdeBoasTree<string>({ bits: 8 });
  map.set(5, "five");
  map.set(1, "one");
  assert.deepEqual([...map.keys()], [1, 5]);
  assert.deepEqual([...map.values()], ["one", "five"]);
  assert.deepEqual([...map.entries()], [[1, "one"], [5, "five"]]);
  const iterator = map[Symbol.iterator]();
  iterator.next();
  map.set(9, "nine");
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  map.clear();
  assert.equal(map.size, 0);
  assert.equal(map.validate(), true);
  assert.deepEqual(map.toArray(), []);
});

test("VanEmdeBoasTree validate detects an inconsistent summary", () => {
  const tree = new VanEmdeBoasTree<string>({ bits: 8 });
  for (let key = 0; key < 16; key++) {
    tree.set(key, `v${key}`);
  }
  const raw = tree as unknown as {
    _root: { summary: { min: number } };
  };
  raw._root.summary.min = 99;
  assert.notEqual(tree.validate(), true);
});

test("XFastTrie validate detects a wrong descendant bound", () => {
  const trie = new XFastTrie<string>({ bits: 8 });
  for (const key of [1, 2, 3, 200]) {
    trie.set(key, `v${key}`);
  }
  const raw = trie as unknown as { _root: { first: number } };
  raw._root.first = 99;
  assert.notEqual(trie.validate(), true);
});

test("YFastTrie splits buckets and validate detects an oversized bucket", () => {
  const trie = new YFastTrie<string>({ bits: 8 });
  for (let key = 0; key < 200; key += 2) {
    trie.set(key, `v${key}`);
  }
  assert.equal(trie.validate(), true);
  const raw = trie as unknown as {
    _maxBucketSize: number;
    _index: { toArray(): Array<[number, { keys: number[] }]> };
  };
  assert.ok(raw._index.toArray().length > 1, "buckets should split");
  raw._maxBucketSize = 0;
  const validation = trie.validate();
  assert.equal(typeof validation, "string");
  assert.match(validation as string, /bucket exceeds/);
});

test("FusionTree builds, queries, and rejects mutation", () => {
  const tree = FusionTree.fromEntries(
    [[9, "nine"], [2, "two"], [9, "updated"], [0, "zero"]],
    { bits: 8 },
  );
  assert.deepEqual(tree.toArray(), [[0, "zero"], [2, "two"], [9, "updated"]]);
  assert.equal(tree.size, 3);
  assert.equal(tree.get(9), "updated");
  assert.deepEqual(tree.min(), [0, "zero"]);
  assert.deepEqual(tree.max(), [9, "updated"]);
  assert.deepEqual(tree.predecessor(9), [2, "two"]);
  assert.deepEqual(tree.successor(2), [9, "updated"]);
  assert.deepEqual([...tree.range(2, 9)].map(([key]) => key), [2, 9]);
  assert.equal(tree.validate(), true);
  assert.throws(() => tree.set(1, "one"), UnsupportedError);
  assert.throws(() => tree.delete(2), UnsupportedError);

  const sorted = FusionTree.fromSortedEntries([[1, "a"], [4, "b"]], { bits: 8 });
  assert.deepEqual(sorted.keys ? [...sorted.keys()] : [], [1, 4]);
  assert.throws(
    () => FusionTree.fromSortedEntries([[4, "a"], [1, "b"]], { bits: 8 }),
    RangeError,
  );

  const byKeys = FusionTree.fromKeys([3, 1, 3, 2], { bits: 8 });
  assert.deepEqual(byKeys.toArray(), [[1, 1], [2, 2], [3, 3]]);

  const restored = FusionTree.deserialize<string>(tree.serialize());
  assert.deepEqual(restored.toArray(), tree.toArray());
  assert.equal(restored.validate(), true);

  const raw = tree as unknown as { _keys: number[] };
  raw._keys.reverse();
  assert.notEqual(tree.validate(), true);
});

test("IntegerPriorityQueue supports duplicates and decreaseKey", () => {
  const queue = new IntegerPriorityQueue({ bits: 8 });
  assert.equal(queue.peek(), undefined);
  assert.equal(queue.pop(), undefined);
  queue.push(9);
  queue.push(3);
  queue.push(3);
  queue.push(7);
  assert.deepEqual(queue.toArray(), [3, 3, 7, 9]);
  assert.equal(queue.size, 4);
  assert.equal(queue.peek(), 3);
  assert.equal(queue.validate(), true);
  assert.equal(queue.decreaseKey(9, 1), true);
  assert.deepEqual(queue.toArray(), [1, 3, 3, 7]);
  assert.equal(queue.decreaseKey(9, 2), false);
  assert.equal(queue.decreaseKey(7, 9), false);
  assert.throws(() => queue.push(-1), RangeError);
  assert.throws(() => queue.decreaseKey(3, 256), RangeError);
  assert.equal(queue.pop(), 1);
  assert.equal(queue.pop(), 3);
  assert.equal(queue.pop(), 3);
  assert.equal(queue.pop(), 7);
  assert.equal(queue.pop(), undefined);
  assert.equal(queue.validate(), true);
});

test("IntegerPriorityQueue serializes and validates counts", () => {
  const queue = new IntegerPriorityQueue({ bits: 8 });
  for (const key of [5, 1, 5, 3, 5]) {
    queue.push(key);
  }
  const json = queue.serialize();
  const record = JSON.parse(json) as { type: unknown; values: unknown };
  assert.equal(record.type, "IntegerPriorityQueue");
  assert.deepEqual(record.values, [1, 3, 5, 5, 5]);
  const restored = IntegerPriorityQueue.deserialize(json);
  assert.deepEqual(restored.toArray(), queue.toArray());
  assert.equal(restored.validate(), true);
  assert.throws(
    () => IntegerPriorityQueue.deserialize({
      type: "IntegerPriorityQueue",
      version: 1,
      bits: 8,
      values: [1, 256],
    }),
    TypeError,
  );
  assert.throws(
    () => IntegerPriorityQueue.deserialize({
      type: "IntegerPriorityQueue",
      version: 1,
      bits: 8,
      values: [1, 1.5],
    }),
    TypeError,
  );

  const raw = queue as unknown as {
    _counts: { _values: Map<number, number> };
  };
  raw._counts._values.set(1, 0);
  assert.notEqual(queue.validate(), true);
});

const rangeTypes = [
  ["VanEmdeBoasTree", (keys: number[]) => {
    const map = new VanEmdeBoasTree<number>({ bits: 16 });
    keys.forEach((key) => map.set(key, key));
    return map;
  }],
  ["XFastTrie", (keys: number[]) => {
    const map = new XFastTrie<number>({ bits: 16 });
    keys.forEach((key) => map.set(key, key));
    return map;
  }],
  ["YFastTrie", (keys: number[]) => {
    const map = new YFastTrie<number>({ bits: 16 });
    keys.forEach((key) => map.set(key, key));
    return map;
  }],
  ["FusionTree", (keys: number[]) => FusionTree.fromKeys(keys, { bits: 16 })],
] as const;

for (const [name, build] of rangeTypes) {
  test(`BUG: ${name} range is output-sensitive instead of scanning every key`, () => {
    const keys = Array.from({ length: 2000 }, (_, index) => index * 3);
    const map = build(keys);
    const raw = map as unknown as { collectKeys: (limit: number) => number[] };
    raw.collectKeys = () => {
      throw new Error("range enumerated the whole map");
    };
    assert.deepEqual([...map.range(300, 309)].map(([key]) => key), [300, 303, 306, 309]);
    assert.deepEqual(
      [...map.range(300, 309, { lo: "exclusive", hi: "exclusive" })].map(([key]) => key),
      [303, 306],
    );
    assert.deepEqual([...map.range(301, 302)].map(([key]) => key), []);
    assert.deepEqual([...map.range(undefined, 4)].map(([key]) => key), [0, 3]);
    assert.deepEqual([...map.range(5994)].map(([key]) => key), [5994, 5997]);
    assert.deepEqual([...map.range(6000, 1)].map(([key]) => key), []);
  });
}

test("BUG: YFastTrie does not re-key its x-fast index on every bucket-minimum update", () => {
  const bits = 32;
  const count = 4096;
  const trie = new YFastTrie<number>({ bits });
  const index = (trie as unknown as {
    _index: { set(key: number, value: unknown): unknown; delete(key: number): boolean };
  })._index;
  let updates = 0;
  const set = index.set.bind(index);
  const remove = index.delete.bind(index);
  index.set = (key, value) => {
    updates++;
    return set(key, value);
  };
  index.delete = (key) => {
    updates++;
    return remove(key);
  };
  for (let key = count; key > 0; key--) {
    trie.set(key * 7, key);
  }
  assert.equal(trie.validate(), true);
  // O(n / w) representative changes, not one O(w) x-fast update per key.
  assert.ok(updates <= (4 * count) / bits, `descending inserts made ${updates} index updates`);
  updates = 0;
  for (let key = 1; key <= count; key++) {
    trie.delete(key * 7);
  }
  assert.equal(trie.size, 0);
  assert.equal(trie.validate(), true);
  assert.ok(updates <= (4 * count) / bits, `ascending deletes made ${updates} index updates`);
});

test("BUG: integer maps normalize the key -0 to 0", () => {
  for (const map of [
    new VanEmdeBoasTree<string>({ bits: 8 }),
    new XFastTrie<string>({ bits: 8 }),
    new YFastTrie<string>({ bits: 8 }),
  ]) {
    map.set(-0, "zero");
    assert.ok(Object.is(map.min()?.[0], 0));
    assert.ok(Object.is(map.toArray()[0]?.[0], 0));
  }
  const tree = FusionTree.fromSortedEntries([[-0, "zero"]], { bits: 8 });
  assert.ok(Object.is(tree.min()?.[0], 0));
  const queue = new IntegerPriorityQueue({ bits: 8 });
  queue.push(-0);
  assert.ok(Object.is(queue.peek(), 0));
});

test("BUG: VanEmdeBoasTree set/delete make one recursive call per level, not O((log log U)^2)", () => {
  const tree = new VanEmdeBoasTree<number>({ bits: 32 });
  tree.set(0, 0);
  const proto = Object.getPrototypeOf(
    (tree as unknown as { _root: object })._root,
  ) as Record<string, (...args: unknown[]) => unknown>;
  const names = ["insert", "delete", "contains", "clear", "successor", "predecessor"];
  const originals = names.map((name) => proto[name] as (...args: unknown[]) => unknown);
  let calls = 0;
  names.forEach((name, index) => {
    const original = originals[index] as (...args: unknown[]) => unknown;
    proto[name] = function (this: unknown, ...args: unknown[]): unknown {
      calls++;
      return original.apply(this, args);
    };
  });
  try {
    // bits 32 -> 16 -> 8 -> 4-bit leaves: three internal levels, each doing
    // at most one deep recursive call plus one O(1) call into an empty
    // cluster, plus the root call.
    const bound = 2 * 3 + 1;
    const random = seeded(0x27_00fe);
    const keys: number[] = [];
    let worstSet = 0;
    for (let index = 0; index < 1500; index++) {
      const key = Math.floor(random() * 0x1_0000_0000);
      if (tree.has(key)) {
        continue;
      }
      calls = 0;
      tree.set(key, index);
      worstSet = Math.max(worstSet, calls);
      keys.push(key);
    }
    let worstDelete = 0;
    for (const key of keys) {
      calls = 0;
      tree.delete(key);
      worstDelete = Math.max(worstDelete, calls);
    }
    assert.ok(worstSet <= bound, `set made ${worstSet} node calls`);
    assert.ok(worstDelete <= bound, `delete made ${worstDelete} node calls`);
  } finally {
    names.forEach((name, index) => {
      proto[name] = originals[index] as (...args: unknown[]) => unknown;
    });
  }
  assert.equal(tree.validate(), true);
  assert.deepEqual(tree.toArray(), [[0, 0]]);
});

test("YFastTrie validate detects an underfull bucket and a bad representative", () => {
  const trie = new YFastTrie<string>({ bits: 8 });
  for (let key = 0; key < 200; key += 2) {
    trie.set(key, `v${key}`);
  }
  assert.equal(trie.validate(), true);
  const raw = trie as unknown as {
    _minBucketSize: number;
    _index: { min(): [number, unknown]; toArray(): Array<[number, { keys: number[] }]> };
  };
  const [, second] = raw._index.toArray()[1] as [number, { keys: number[] }];
  const saved = second.keys[0] as number;
  second.keys[0] = 255;
  assert.notEqual(trie.validate(), true);
  second.keys[0] = saved;
  assert.equal(trie.validate(), true);
  raw._minBucketSize = 1000;
  assert.match(trie.validate() as string, /below its minimum/);
});
