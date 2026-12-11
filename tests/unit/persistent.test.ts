import test from "node:test";
import assert from "node:assert/strict";

import {
  FullyPersistentMap,
  PartiallyPersistentMap,
  PersistentDeque,
  PersistentList,
  PersistentMap,
  PersistentVector,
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

function ascending(map: ReadonlyMap<number, string>): Array<[number, string]> {
  return [...map.entries()].sort((left, right) => left[0] - right[0]);
}

test("PersistentList shares cons cells and leaves old versions unchanged", () => {
  const empty = PersistentList.empty<number>();
  const one = empty.push(1);
  const two = one.push(2);
  const three = two.push(3);

  assert.equal(empty.size, 0);
  assert.equal(empty.pop(), empty);
  assert.equal(empty.peek(), undefined);
  assert.deepEqual(three.toArray(), [3, 2, 1]);
  assert.deepEqual(two.toArray(), [2, 1]);
  assert.deepEqual(one.toArray(), [1]);
  assert.equal(three.peek(), 3);
  assert.equal(three.get(0), 3);
  assert.equal(three.get(2), 1);
  assert.equal(three.get(3), undefined);
  assert.equal(three.pop().peek(), 2);
  assert.equal(three.size, 3);
  assert.equal(three.validate(), true);
  assert.deepEqual([...three], [3, 2, 1]);
  assert.equal(PersistentList.from([1, 2, 3]).validate(), true);
  assert.deepEqual(PersistentList.from([1, 2, 3]).toArray(), [1, 2, 3]);

  const restored = PersistentList.deserialize(three.serialize());
  assert.deepEqual(restored.toArray(), [3, 2, 1]);
  assert.throws(() => three.push(undefined as unknown as number), TypeError);
  assert.throws(() => three.clear(), UnsupportedError);
  assert.throws(() => three.get(0.5), TypeError);
});

test("PersistentVector differential-tests against an array across trie boundaries", () => {
  const random = seeded(0x28_0001);
  let vector = PersistentVector.empty<number>();
  const model: number[] = [];
  const snapshots: Array<[PersistentVector<number>, number[]]> = [];
  let nextValue = 0;

  for (let step = 0; step < 3000; step++) {
    const choice = random();
    if (choice < 0.58 || model.length === 0) {
      const value = nextValue++;
      vector = vector.push(value);
      model.push(value);
    } else if (choice < 0.78) {
      vector = vector.pop();
      model.pop();
    } else if (choice < 0.92) {
      const index = randomInt(random, 0, model.length - 1);
      const value = nextValue++;
      vector = vector.set(index, value);
      model[index] = value;
    } else {
      const index = randomInt(random, -2, model.length + 2);
      assert.equal(vector.get(index), model[index], `get(${index})`);
    }

    assert.equal(vector.size, model.length, `size at step ${step}`);
    assert.equal(vector.validate(), true, `validate at step ${step}`);

    if (step % 50 === 0) {
      snapshots.push([vector, model.slice()]);
    }
    if (step % 97 === 0) {
      assert.deepEqual(vector.toArray(), model, `contents at step ${step}`);
    }
  }

  for (const [snapshot, expected] of snapshots) {
    assert.deepEqual(snapshot.toArray(), expected);
    assert.equal(snapshot.validate(), true);
  }

  const restored = PersistentVector.deserialize(vector.serialize());
  assert.deepEqual(restored.toArray(), model);
  assert.equal(restored.validate(), true);
  assert.deepEqual(PersistentVector.from(model).toArray(), model);
  assert.throws(() => vector.set(model.length, 0), RangeError);
  assert.throws(() => vector.set(-1, 0), RangeError);
  assert.throws(() => vector.push(undefined as unknown as number), TypeError);
  assert.throws(() => vector.clear(), UnsupportedError);
  assert.throws(() => vector.get(0.5), TypeError);
  assert.equal(vector.pop().pop().size, Math.max(0, vector.size - 2));
});

test("PersistentVector drains across the 32^3 boundary without corruption", () => {
  let vector = PersistentVector.empty<number>();
  for (let value = 0; value < 34_000; value++) {
    vector = vector.push(value);
  }
  assert.equal(vector.size, 34_000);
  assert.equal(vector.validate(), true);
  for (let index = 0; index < 34_000; index += 137) {
    assert.equal(vector.get(index), index);
  }
  const empty = PersistentVector.empty<number>();
  for (let size = 34_000; size > 0; size--) {
    vector = vector.pop();
    assert.equal(vector.size, size - 1);
    if (size % 997 === 0) {
      assert.equal(vector.validate(), true);
    }
  }
  assert.equal(vector.size, 0);
  assert.equal(vector.pop(), vector);
  assert.equal(vector.validate(), true);
  assert.equal(PersistentVector.empty<number>().pop().size, 0);
  assert.equal(empty.validate(), true);
});

test("PersistentDeque differential-tests both ends and preserves snapshots", () => {
  const random = seeded(0x28_0002);
  let deque = PersistentDeque.empty<number>();
  const model: number[] = [];
  const snapshots: Array<[PersistentDeque<number>, number[]]> = [];
  let nextValue = 0;

  for (let step = 0; step < 2500; step++) {
    const choice = random();
    if (choice < 0.3) {
      const value = nextValue++;
      deque = deque.pushFront(value);
      model.unshift(value);
    } else if (choice < 0.6) {
      const value = nextValue++;
      deque = deque.pushBack(value);
      model.push(value);
    } else if (choice < 0.78 && model.length > 0) {
      deque = deque.popFront();
      model.shift();
    } else if (choice < 0.96 && model.length > 0) {
      deque = deque.popBack();
      model.pop();
    } else {
      assert.equal(deque.front(), model[0], `front at step ${step}`);
      assert.equal(deque.back(), model[model.length - 1], `back at step ${step}`);
    }

    assert.equal(deque.size, model.length, `size at step ${step}`);
    assert.equal(deque.validate(), true, `validate at step ${step}`);
    assert.equal(deque.front(), model[0]);
    assert.equal(deque.back(), model[model.length - 1]);

    if (step % 40 === 0) {
      snapshots.push([deque, model.slice()]);
    }
    if (step % 89 === 0) {
      assert.deepEqual(deque.toArray(), model, `contents at step ${step}`);
    }
  }

  for (const [snapshot, expected] of snapshots) {
    assert.deepEqual(snapshot.toArray(), expected);
    assert.equal(snapshot.validate(), true);
  }

  const restored = PersistentDeque.deserialize(deque.serialize());
  assert.deepEqual(restored.toArray(), model);
  assert.equal(restored.validate(), true);
  assert.deepEqual(PersistentDeque.from(model).toArray(), model);
  const empty = PersistentDeque.empty<number>();
  assert.equal(empty.popFront(), empty);
  assert.equal(empty.popBack(), empty);
  assert.equal(empty.front(), undefined);
  assert.equal(empty.back(), undefined);
  assert.throws(() => empty.pushBack(undefined as unknown as number), TypeError);
  assert.throws(() => empty.clear(), UnsupportedError);
});

test("PersistentDeque balances long runs on one side", () => {
  let deque = PersistentDeque.empty<number>();
  for (let value = 0; value < 2000; value++) {
    deque = deque.pushFront(value);
    assert.equal(deque.front(), value);
    assert.equal(deque.back(), 0);
  }
  assert.equal(deque.validate(), true);
  assert.equal(deque.size, 2000);
  assert.deepEqual(
    deque.toArray().slice(0, 3),
    [1999, 1998, 1997],
  );
  for (let value = 0; value < 1999; value++) {
    deque = deque.popBack();
    assert.equal(deque.size, 1999 - value);
  }
  assert.equal(deque.size, 1);
  assert.equal(deque.front(), 1999);
  assert.equal(deque.back(), 1999);
  assert.equal(deque.validate(), true);
  assert.equal(deque.popFront().size, 0);
});

test("PersistentMap differential-tests against a Map and preserves old versions", () => {
  const random = seeded(0x28_0003);
  let map = PersistentMap.empty<number, string>((left, right) => left - right);
  const model = new Map<number, string>();
  const snapshots: Array<[PersistentMap<number, string>, Map<number, string>]> = [];

  for (let step = 0; step < 2000; step++) {
    const key = randomInt(random, 0, 300);
    const choice = random();
    if (choice < 0.55) {
      const value = `v${step}`;
      map = map.set(key, value);
      model.set(key, value);
    } else if (choice < 0.75) {
      map = map.delete(key);
      model.delete(key);
    } else if (choice < 0.9) {
      assert.equal(map.get(key), model.get(key), `get(${key})`);
      assert.equal(map.has(key), model.has(key), `has(${key})`);
    } else {
      const lo = randomInt(random, 0, 300);
      const hi = randomInt(random, 0, 300);
      const expected = ascending(model).filter(
        ([entryKey]) => entryKey >= lo && entryKey <= hi,
      );
      assert.deepEqual([...map.range(lo, hi)], expected, `range(${lo}, ${hi})`);
    }

    assert.equal(map.size, model.size, `size at step ${step}`);
    assert.equal(map.validate(), true, `validate at step ${step}`);
    if (step % 40 === 0) {
      snapshots.push([
        map,
        new Map(model),
      ]);
    }
    if (step % 67 === 0) {
      assert.deepEqual(map.toArray(), ascending(model), `contents at step ${step}`);
      assert.deepEqual(map.min(), ascending(model)[0]);
      const ordered = ascending(model);
      assert.deepEqual(map.max(), ordered[ordered.length - 1]);
    }
  }

  for (const [snapshot, expected] of snapshots) {
    assert.deepEqual(snapshot.toArray(), ascending(expected));
    assert.equal(snapshot.validate(), true);
  }

  const restored = PersistentMap.deserialize<number, string>(
    map.serialize(),
    (left, right) => left - right,
  );
  assert.deepEqual(restored.toArray(), ascending(model));
  assert.equal(restored.validate(), true);
  assert.deepEqual([...map.keys()], ascending(model).map(([key]) => key));
  assert.deepEqual([...map.values()], ascending(model).map(([, value]) => value));
  assert.equal(PersistentMap.fromEntries(ascending(model)).size, model.size);

  const empty = PersistentMap.empty<number, string>();
  assert.equal(empty.delete(1), empty);
  assert.equal(empty.min(), undefined);
  assert.equal(empty.max(), undefined);
  assert.deepEqual([...empty.range()], []);
  assert.throws(() => empty.set(undefined as unknown as number, "x"), TypeError);
  assert.throws(() => empty.set(1, undefined as unknown as string), TypeError);
  assert.throws(() => empty.clear(), UnsupportedError);
});

test("PersistentMap supports custom comparators and rejects malformed serialization", () => {
  const compare = (left: string, right: string): number => left.localeCompare(right);
  const map = PersistentMap.empty<string, number>(compare)
    .set("b", 2)
    .set("a", 1)
    .set("c", 3);
  assert.equal(map.compare, compare);
  assert.deepEqual(map.toArray(), [["a", 1], ["b", 2], ["c", 3]]);
  assert.deepEqual([...map.range("a", "b")], [["a", 1], ["b", 2]]);
  assert.equal(map.validate(), true);

  const parsed = JSON.parse(map.serialize()) as Record<string, unknown>;
  parsed.entries = [["b", 2], ["a", 1], ["c", 3]];
  assert.throws(() => PersistentMap.deserialize(parsed, compare), TypeError);
  assert.throws(() => PersistentMap.deserialize("{\"type\":\"Other\"}", compare), TypeError);
});

test("PartiallyPersistentMap keeps every version readable and rejects old updates", () => {
  const random = seeded(0x28_0004);
  const history = new PartiallyPersistentMap<number, string>(
    (left, right) => left - right,
  );
  const versions: Map<number, string>[] = [new Map()];

  for (let step = 0; step < 600; step++) {
    const parent = new Map(versions[history.latest] as Map<number, string>);
    const key = randomInt(random, 0, 60);
    let id: number;
    if (random() < 0.68) {
      const value = `v${step}`;
      id = history.set(key, value);
      parent.set(key, value);
    } else {
      id = history.delete(key);
      parent.delete(key);
    }
    assert.equal(id, versions.length);
    versions.push(parent);
    assert.equal(history.latest, id);
    assert.equal(history.versionCount, versions.length);
    assert.equal(history.validate(), true, `validate at step ${step}`);

    const checkVersion = randomInt(random, 0, id);
    const expected = versions[checkVersion] as Map<number, string>;
    assert.equal(history.size(checkVersion), expected.size);
    assert.deepEqual([...history.entries(checkVersion)], ascending(expected));
    const checkKey = randomInt(random, 0, 60);
    assert.equal(history.get(checkKey, checkVersion), expected.get(checkKey));
    assert.equal(history.get(checkKey), (versions[id] as Map<number, string>).get(checkKey));
  }

  for (let version = 0; version < versions.length; version++) {
    assert.deepEqual([...history.entries(version)], ascending(versions[version] as Map<number, string>));
  }

  assert.throws(() => history.set(1, "x", 0), UnsupportedError);
  assert.throws(() => history.delete(1, 0), UnsupportedError);
  assert.throws(() => history.get(1, history.latest + 1), RangeError);
  assert.throws(() => history.size(-1), RangeError);

  const restored = PartiallyPersistentMap.deserialize<number, string>(
    history.serialize(),
    (left, right) => left - right,
  );
  assert.equal(restored.versionCount, history.versionCount);
  assert.equal(restored.latest, history.latest);
  for (let version = 0; version < versions.length; version++) {
    assert.deepEqual(
      [...restored.entries(version)],
      ascending(versions[version] as Map<number, string>),
    );
  }
  assert.equal(restored.validate(), true);
});

test("FullyPersistentMap branches from any live version", () => {
  const random = seeded(0x28_0005);
  const history = new FullyPersistentMap<number, string>(
    (left, right) => left - right,
  );
  const versions: Map<number, string>[] = [new Map()];

  for (let step = 0; step < 800; step++) {
    const source = randomInt(random, 0, history.latest);
    const parent = new Map(versions[source] as Map<number, string>);
    const key = randomInt(random, 0, 50);
    let id: number;
    if (random() < 0.7) {
      const value = `v${step}`;
      id = history.set(key, value, source);
      parent.set(key, value);
    } else {
      id = history.delete(key, source);
      parent.delete(key);
    }
    assert.equal(id, versions.length);
    versions.push(parent);
    assert.equal(history.latest, id);
    assert.equal(history.validate(), true, `validate at step ${step}`);

    const checkVersion = randomInt(random, 0, id);
    const expected = versions[checkVersion] as Map<number, string>;
    assert.equal(history.size(checkVersion), expected.size);
    assert.deepEqual([...history.entries(checkVersion)], ascending(expected));
    assert.equal(
      history.get(key, checkVersion),
      expected.get(key),
      `version ${checkVersion} key ${key}`,
    );
  }

  for (let version = 0; version < versions.length; version++) {
    assert.deepEqual([...history.entries(version)], ascending(versions[version] as Map<number, string>));
  }

  const restored = FullyPersistentMap.deserialize<number, string>(
    history.serialize(),
    (left, right) => left - right,
  );
  assert.equal(restored.versionCount, history.versionCount);
  for (let version = 0; version < versions.length; version++) {
    assert.deepEqual(
      [...restored.entries(version)],
      ascending(versions[version] as Map<number, string>),
    );
  }
  assert.equal(restored.validate(), true);
  assert.throws(() => history.get(1, -1), RangeError);
  assert.throws(() => history.set(1, "x", history.latest + 1), RangeError);
});

test("versioned map validation detects a stale timestamp and a broken version list", () => {
  const source = new FullyPersistentMap<number, string>();
  source.set(1, "one");
  source.set(2, "two");
  source.set(3, "three");
  assert.equal(source.validate(), true);

  const stale = FullyPersistentMap.deserialize(source.serialize());
  const staleInternal = stale as unknown as {
    _roots: Array<{ version: number; left: { version: number } | null } | null>;
  };
  const root = staleInternal._roots[stale.latest];
  assert.ok(root !== null);
  root!.version = stale.latest + 10;
  assert.equal(typeof stale.validate(), "string");

  const broken = FullyPersistentMap.deserialize(source.serialize());
  const brokenInternal = broken as unknown as {
    _parents: Array<number | null>;
  };
  brokenInternal._parents[1] = 1;
  assert.equal(typeof broken.validate(), "string");

  const parsed = JSON.parse(source.serialize()) as Record<string, unknown>;
  const parents = parsed.parents as Array<number | null>;
  parents[1] = 1;
  assert.throws(
    () => FullyPersistentMap.deserialize(parsed),
    TypeError,
  );

  const unsorted = JSON.parse(source.serialize()) as Record<string, unknown>;
  const versions = unsorted.versions as Array<Array<[number, string]>>;
  const last = versions[versions.length - 1] as Array<[number, string]>;
  last.reverse();
  assert.throws(() => FullyPersistentMap.deserialize(unsorted), TypeError);
});
