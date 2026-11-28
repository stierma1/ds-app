import test from "node:test";
import assert from "node:assert/strict";
import {
  ConcurrentModificationError,
} from "../../src/core/index.ts";
import type { OrderedMap } from "../../src/core/index.ts";

/**
 * Constructor and static factory hooks for one ordered-map implementation. Every Phase 4 search
 * tree (balanced, splay, randomized, finger-search, and B-tree families) can be driven through this
 * shape, so the same behavioral suite runs against all of them.
 */
export interface OrderedMapFactory {
  /** Human-readable implementation name used in test titles and assertion messages. */
  readonly name: string;
  /** Serialized `type` value the implementation writes. */
  readonly type: string;
  /** Build an empty map with natural numeric key order. A seed is used by randomized variants. */
  create(seed?: number): OrderedMap<number, string>;
  /** Rebuild a map from its serialized payload with the same comparator and seed. */
  deserialize(json: unknown, seed?: number): OrderedMap<number, string>;
}

export interface ConformanceOptions {
  /** Number of randomized differential steps. */
  readonly steps?: number;
  /** Key universe for randomized operations. */
  readonly keyRange?: number;
  /** Skip the serialization round-trip for implementations that document a deviation. */
  readonly skipSerialization?: boolean;
  /** Skip mutation-during-iteration checks for implementations that document a deviation. */
  readonly skipIteratorInvalidation?: boolean;
}

function sortedKeys(model: ReadonlyMap<number, string>): number[] {
  return [...model.keys()].sort((a, b) => a - b);
}

function rangeKeys(
  iterator: IterableIterator<[number, string]>,
): number[] {
  return [...iterator].map((entry) => entry[0]);
}

function expectedRange(
  model: ReadonlyMap<number, string>,
  lo: number | undefined,
  hi: number | undefined,
  loInclusive: boolean,
  hiInclusive: boolean,
): number[] {
  return sortedKeys(model).filter((key) => {
    if (lo !== undefined) {
      if (loInclusive ? key < lo : key <= lo) {
        return false;
      }
    }
    if (hi !== undefined) {
      if (hiInclusive ? key > hi : key >= hi) {
        return false;
      }
    }
    return true;
  });
}

function expectedPredecessor(
  keys: readonly number[],
  key: number,
): number | undefined {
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

function expectedSuccessor(
  keys: readonly number[],
  key: number,
): number | undefined {
  for (const candidate of keys) {
    if (candidate > key) {
      return candidate;
    }
  }
  return undefined;
}

function assertMatchesModel(
  map: OrderedMap<number, string>,
  model: ReadonlyMap<number, string>,
  label: string,
): void {
  const keys = sortedKeys(model);
  const expectedEntries = keys.map(
    (key): [number, string] => [key, model.get(key) as string],
  );

  assert.equal(map.size, model.size, `${label}: size`);
  assert.equal(map.isEmpty(), model.size === 0, `${label}: isEmpty`);
  assert.equal(map.validate(), true, `${label}: validate`);
  assert.deepEqual(map.toArray(), expectedEntries, `${label}: toArray`);
  assert.deepEqual([...map.keys()], keys, `${label}: keys`);
  assert.deepEqual(
    [...map.values()],
    keys.map((key) => model.get(key)),
    `${label}: values`,
  );
  assert.deepEqual([...map.entries()], expectedEntries, `${label}: entries`);
  assert.deepEqual([...map], expectedEntries, `${label}: iterator`);

  for (const key of keys) {
    assert.equal(map.get(key), model.get(key), `${label}: get(${key})`);
    assert.equal(map.has(key), true, `${label}: has(${key})`);
    assert.equal(map.indexOf(key), keys.indexOf(key), `${label}: indexOf(${key})`);
  }
  for (let index = 0; index < keys.length; index++) {
    assert.deepEqual(
      map.at(index),
      [keys[index], model.get(keys[index] as number)],
      `${label}: at(${index})`,
    );
  }

  const missingKeys = [-1, 0, 4, 6, 10, 1000];
  for (const key of missingKeys) {
    if (!model.has(key)) {
      assert.equal(map.get(key), undefined, `${label}: missing get(${key})`);
      assert.equal(map.has(key), false, `${label}: missing has(${key})`);
      assert.equal(map.indexOf(key), -1, `${label}: missing indexOf(${key})`);
    }
    const predecessor = expectedPredecessor(keys, key);
    const successor = expectedSuccessor(keys, key);
    assert.deepEqual(
      map.predecessor(key),
      predecessor === undefined
        ? undefined
        : [predecessor, model.get(predecessor)],
      `${label}: predecessor(${key})`,
    );
    assert.deepEqual(
      map.successor(key),
      successor === undefined ? undefined : [successor, model.get(successor)],
      `${label}: successor(${key})`,
    );
  }

  if (keys.length === 0) {
    assert.equal(map.min(), undefined, `${label}: empty min`);
    assert.equal(map.max(), undefined, `${label}: empty max`);
  } else {
    const first = keys[0] as number;
    const last = keys[keys.length - 1] as number;
    assert.deepEqual(map.min(), [first, model.get(first)], `${label}: min`);
    assert.deepEqual(map.max(), [last, model.get(last)], `${label}: max`);
  }

  assert.deepEqual(rangeKeys(map.range()), keys, `${label}: full range`);
  for (let lo = -1; lo <= 10; lo += 3) {
    for (let hi = lo; hi <= 11; hi += 4) {
      assert.deepEqual(
        rangeKeys(map.range(lo, hi)),
        expectedRange(model, lo, hi, true, true),
        `${label}: range(${lo}, ${hi})`,
      );
      assert.deepEqual(
        rangeKeys(map.range(lo, hi, { lo: "exclusive", hi: "exclusive" })),
        expectedRange(model, lo, hi, false, false),
        `${label}: range(${lo}, ${hi}) exclusive`,
      );
    }
  }
}

/**
 * Registers the shared ordered-map conformance suite for one implementation. The suite covers the
 * entire `OrderedMap` contract, verifies `validate()` after every mutation, checks a serialization
 * round trip, and drives a randomized differential comparison against a sorted `Map` reference.
 */
export function runOrderedMapConformance(
  factory: OrderedMapFactory,
  options: ConformanceOptions = {},
): void {
  const steps = options.steps ?? 600;
  const keyRange = options.keyRange ?? 80;
  const seed = 0x5eed;

  test(`${factory.name} passes the shared ordered-map conformance suite`, () => {
    const map = factory.create(seed);
    const model = new Map<number, string>();
    assert.equal(map.size, 0);
    assert.equal(map.isEmpty(), true);
    assert.equal(map.validate(), true);
    assert.deepEqual(map.toArray(), []);
    assert.deepEqual([...map.range()], []);
    assert.equal(map.min(), undefined);
    assert.equal(map.max(), undefined);
    assert.equal(map.predecessor(0), undefined);
    assert.equal(map.successor(0), undefined);
    assert.equal(map.at(0), undefined);
    assert.equal(map.indexOf(0), -1);
    assertMatchesModel(map, model, "empty");

    for (const key of [5, 2, 8, 1, 9, 3, 7]) {
      const value = `v${key}`;
      assert.equal(map.set(key, value), map, "set returns this");
      model.set(key, value);
      assertMatchesModel(map, model, `after set(${key})`);
    }

    assert.equal(map.set(5, "updated"), map);
    model.set(5, "updated");
    assertMatchesModel(map, model, "after replacement");
    assert.equal(map.size, 7);

    assert.equal(map.delete(4), false);
    assert.equal(map.delete(5), true);
    model.delete(5);
    assertMatchesModel(map, model, "after delete");

    for (const key of [1, 2, 3, 7, 8, 9]) {
      assert.equal(map.delete(key), true);
      model.delete(key);
      assertMatchesModel(map, model, `after delete(${key})`);
    }
    assert.equal(map.isEmpty(), true);
  });

  test(`${factory.name} validates arguments and range options`, () => {
    const map = factory.create(seed);
    assert.throws(() => map.at(0.5), TypeError);
    assert.throws(() => map.range(1, 2, { lo: "bad" as never }), TypeError);
    assert.throws(() => map.range(1, 2, { hi: "bad" as never }), TypeError);
    assert.equal(map.at(-1), undefined);
    assert.equal(map.at(0), undefined);
    assert.equal(map.validate(), true);
  });

  if (options.skipSerialization !== true) {
    test(`${factory.name} serializes and deserializes a valid map`, () => {
      const map = factory.create(seed);
      const model = new Map<number, string>();
      for (const key of [10, 2, 7, 4, 12, 1]) {
        map.set(key, `v${key}`);
        model.set(key, `v${key}`);
      }
      const json = map.serialize();
      const record = JSON.parse(json) as { type?: unknown; version?: unknown };
      assert.equal(record.type, factory.type, "serialized type");
      assert.equal(record.version, 1, "serialized version");

      const restored = factory.deserialize(json, seed);
      assertMatchesModel(restored, model, "deserialized");
      const deepRestored = factory.deserialize(record, seed);
      assertMatchesModel(deepRestored, model, "deserialized record");
    });
  }

  if (options.skipIteratorInvalidation !== true) {
    test(`${factory.name} invalidates live iterators on mutation`, () => {
      const map = factory.create(seed);
      map.set(1, "one");
      map.set(2, "two");
      const iterator = map[Symbol.iterator]();
      iterator.next();
      map.set(3, "three");
      assert.throws(() => iterator.next(), ConcurrentModificationError);
      assert.equal(map.validate(), true);
    });
  }

  test(`${factory.name} matches a sorted reference over randomized operations`, () => {
    const map = factory.create(seed);
    const model = new Map<number, string>();
    let state = seed >>> 0;
    const random = (): number => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 0x100000000;
    };

    for (let step = 0; step < steps; step++) {
      const key = Math.floor(random() * keyRange);
      const choice = random();
      if (choice < 0.45) {
        const value = `v${step}`;
        map.set(key, value);
        model.set(key, value);
      } else if (choice < 0.68) {
        assert.equal(
          map.delete(key),
          model.delete(key),
          `step ${step}: delete(${key})`,
        );
      } else if (choice < 0.8) {
        assert.equal(map.get(key), model.get(key), `step ${step}: get(${key})`);
        assert.equal(map.has(key), model.has(key), `step ${step}: has(${key})`);
      } else if (choice < 0.9) {
        const keys = sortedKeys(model);
        const index = Math.floor(random() * (keys.length + 2)) - 1;
        const expected =
          index >= 0 && index < keys.length ? keys[index] : undefined;
        assert.deepEqual(
          map.at(index),
          expected === undefined ? undefined : [expected, model.get(expected)],
          `step ${step}: at(${index})`,
        );
      } else {
        const keys = sortedKeys(model);
        const predecessor = expectedPredecessor(keys, key);
        const successor = expectedSuccessor(keys, key);
        assert.deepEqual(
          map.predecessor(key),
          predecessor === undefined
            ? undefined
            : [predecessor, model.get(predecessor)],
          `step ${step}: predecessor(${key})`,
        );
        assert.deepEqual(
          map.successor(key),
          successor === undefined
            ? undefined
            : [successor, model.get(successor)],
          `step ${step}: successor(${key})`,
        );
      }

      if (step % 50 === 0) {
        assertMatchesModel(map, model, `step ${step}`);
      } else {
        assert.equal(map.validate(), true, `step ${step}: validate`);
      }
    }
    assertMatchesModel(map, model, "final");

    map.clear();
    model.clear();
    assertMatchesModel(map, model, "after clear");
  });
}
