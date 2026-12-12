import test from "node:test";
import assert from "node:assert/strict";

import {
  ConcurrentModificationError,
  LcpTree,
  StringBTree,
} from "../../src/index.ts";
import type { StringCollation, StringDictionary } from "../../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

const ALPHABET = ["a", "b", "c", "d", "é", "😀", "\uFFFD", "\uD800"];

function randomKey(random: () => number, maxLength = 6): string {
  const length = Math.floor(random() * (maxLength + 1));
  let key = "";
  for (let index = 0; index < length; index++) {
    key += ALPHABET[Math.floor(random() * ALPHABET.length)];
  }
  return key;
}

function codePointCollation(a: string, b: string): number {
  const left = [...a];
  const right = [...b];
  const shared = Math.min(left.length, right.length);
  for (let index = 0; index < shared; index++) {
    const leftPoint = (left[index] as string).codePointAt(0) as number;
    const rightPoint = (right[index] as string).codePointAt(0) as number;
    if (leftPoint !== rightPoint) {
      return leftPoint < rightPoint ? -1 : 1;
    }
  }
  return left.length === right.length ? 0 : left.length < right.length ? -1 : 1;
}

function compareFor(collation: StringCollation): (a: string, b: string) => number {
  return collation === "codeunit"
    ? (a, b) => (a < b ? -1 : a > b ? 1 : 0)
    : codePointCollation;
}

function directLcp(a: string, b: string, collation: StringCollation): number {
  if (collation === "codeunit") {
    let index = 0;
    while (index < a.length && index < b.length && a[index] === b[index]) {
      index++;
    }
    return index;
  }
  const left = [...a];
  const right = [...b];
  let index = 0;
  while (
    index < left.length &&
    index < right.length &&
    left[index] === right[index]
  ) {
    index++;
  }
  return index;
}

function isPrefix(
  prefix: string,
  key: string,
  collation: StringCollation,
): boolean {
  if (collation === "codeunit") {
    return key.startsWith(prefix);
  }
  const prefixPoints = [...prefix];
  const keyPoints = [...key];
  if (prefixPoints.length > keyPoints.length) {
    return false;
  }
  for (let index = 0; index < prefixPoints.length; index++) {
    if (prefixPoints[index] !== keyPoints[index]) {
      return false;
    }
  }
  return true;
}

interface DictionaryFactory {
  readonly name: string;
  create(collation?: StringCollation): StringDictionary<number>;
}

const factories: DictionaryFactory[] = [
  {
    name: "LcpTree",
    create: (collation = "codeunit") =>
      new LcpTree<number>({ collation }),
  },
  {
    name: "StringBTree",
    create: (collation = "codeunit") =>
      new StringBTree<number>({ collation, blockSize: 4 }),
  },
];

function sortedKeys(
  model: ReadonlyMap<string, number>,
  compare: (a: string, b: string) => number,
): string[] {
  return [...model.keys()].sort(compare);
}

function assertMatchesModel(
  dictionary: StringDictionary<number>,
  model: ReadonlyMap<string, number>,
  collation: StringCollation,
  label: string,
): void {
  const compare = compareFor(collation);
  const keys = sortedKeys(model, compare);
  const entries = keys.map((key): [string, number] => [key, model.get(key) as number]);

  assert.equal(dictionary.size, model.size, `${label}: size`);
  assert.equal(dictionary.isEmpty(), model.size === 0, `${label}: isEmpty`);
  assert.equal(dictionary.validate(), true, `${label}: validate`);
  assert.deepEqual(dictionary.toArray(), entries, `${label}: toArray`);
  assert.deepEqual([...dictionary.keys()], keys, `${label}: keys`);
  assert.deepEqual(
    [...dictionary.values()],
    keys.map((key) => model.get(key)),
    `${label}: values`,
  );
  assert.deepEqual([...dictionary.entries()], entries, `${label}: entries`);
  assert.deepEqual([...dictionary], entries, `${label}: iterator`);

  for (let index = 0; index < keys.length; index++) {
    const key = keys[index] as string;
    assert.equal(dictionary.get(key), model.get(key), `${label}: get(${key})`);
    assert.equal(dictionary.has(key), true, `${label}: has(${key})`);
    assert.equal(dictionary.indexOf(key), index, `${label}: indexOf(${key})`);
    assert.deepEqual(
      dictionary.at(index),
      [key, model.get(key)],
      `${label}: at(${index})`,
    );
  }
  for (const index of [-1, keys.length, keys.length + 1]) {
    assert.equal(dictionary.at(index), undefined, `${label}: at(${index})`);
  }
  assert.equal(dictionary.min() === undefined, keys.length === 0, `${label}: min`);
  assert.equal(dictionary.max() === undefined, keys.length === 0, `${label}: max`);
  if (keys.length > 0) {
    assert.deepEqual(dictionary.min(), [keys[0], model.get(keys[0] as string)]);
    const last = keys[keys.length - 1] as string;
    assert.deepEqual(dictionary.max(), [last, model.get(last)]);
  }

  for (const query of ["", "a", "abc", "b", "zzz", "😀", "\uD800"]) {
    if (!model.has(query)) {
      assert.equal(dictionary.get(query), undefined, `${label}: missing get`);
      assert.equal(dictionary.has(query), false, `${label}: missing has`);
      assert.equal(dictionary.indexOf(query), -1, `${label}: missing indexOf`);
    }
    const expectedPredecessor = keys.filter((key) => compare(key, query) < 0).at(-1);
    const expectedSuccessor = keys.find((key) => compare(key, query) > 0);
    assert.deepEqual(
      dictionary.predecessor(query),
      expectedPredecessor === undefined
        ? undefined
        : [expectedPredecessor, model.get(expectedPredecessor)],
      `${label}: predecessor(${query})`,
    );
    assert.deepEqual(
      dictionary.successor(query),
      expectedSuccessor === undefined
        ? undefined
        : [expectedSuccessor, model.get(expectedSuccessor)],
      `${label}: successor(${query})`,
    );

    const expectedPrefix = keys.filter((key) =>
      isPrefix(query, key, collation));
    assert.deepEqual(
      [...dictionary.prefixRange(query)].map(([key]) => key),
      expectedPrefix,
      `${label}: prefixRange(${query})`,
    );
    const candidateQuery = query + "tail";
    const prefixes = keys.filter((key) =>
      isPrefix(key, candidateQuery, collation));
    let longest: string | undefined;
    for (const key of prefixes) {
      if (longest === undefined || key.length > longest.length) {
        longest = key;
      }
    }
    assert.deepEqual(
      dictionary.longestPrefix(candidateQuery),
      longest === undefined ? undefined : [longest, model.get(longest)],
      `${label}: longestPrefix(${query})`,
    );
  }

  if (keys.length > 0) {
    const first = keys[0] as string;
    const last = keys[keys.length - 1] as string;
    assert.deepEqual(
      [...dictionary.range(first, last)].map(([key]) => key),
      keys,
      `${label}: full range`,
    );
    assert.deepEqual(
      [...dictionary.range(first, last, { lo: "exclusive", hi: "exclusive" })].map(
        ([key]) => key,
      ),
      keys.slice(1, -1),
      `${label}: exclusive range`,
    );
  }
}

for (const factory of factories) {
  for (const collation of ["codeunit", "codepoint"] as const) {
    test(`${factory.name} (${collation}) matches a sorted reference`, () => {
      const random = seeded(0x38_00 + collation.length);
      const dictionary = factory.create(collation);
      const model = new Map<string, number>();
      assertMatchesModel(dictionary, model, collation, "empty");

      for (let step = 0; step < 500; step++) {
        const key = randomKey(random);
        const choice = random();
        if (choice < 0.55) {
          assert.equal(dictionary.set(key, step), dictionary, "set returns this");
          model.set(key, step);
        } else if (choice < 0.8) {
          assert.equal(dictionary.delete(key), model.delete(key), `delete(${key})`);
        } else if (choice < 0.9) {
          assert.equal(dictionary.get(key), model.get(key), `get(${key})`);
        } else {
          const keys = sortedKeys(model, compareFor(collation));
          const query = randomKey(random);
          const predecessor = keys
            .filter((candidate) => compareFor(collation)(candidate, query) < 0)
            .at(-1);
          assert.deepEqual(
            dictionary.predecessor(query),
            predecessor === undefined
              ? undefined
              : [predecessor, model.get(predecessor)],
          );
        }
        if (step % 25 === 0) {
          assertMatchesModel(dictionary, model, collation, `step ${step}`);
        } else {
          assert.equal(dictionary.validate(), true, `step ${step}: validate`);
        }
      }
      assertMatchesModel(dictionary, model, collation, "final");

      for (const left of model.keys()) {
        for (const right of model.keys()) {
          assert.equal(
            dictionary.lcp(left, right),
            directLcp(left, right, collation),
            `lcp(${left}, ${right})`,
          );
        }
      }

      dictionary.clear();
      model.clear();
      assertMatchesModel(dictionary, model, collation, "after clear");
    });
  }
}

test("documented LcpTree example", () => {
  const dictionary = new LcpTree<number>();
  dictionary
    .set("interval", 1)
    .set("internal", 2)
    .set("internet", 3)
    .set("trie", 4);
  assert.deepEqual(
    [...dictionary.prefixRange("inter")].map(([key]) => key),
    ["internal", "internet", "interval"],
  );
  assert.deepEqual(dictionary.longestPrefix("internetworking"), ["internet", 3]);
  assert.equal(dictionary.lcp("internal", "internet"), 6);
  assert.equal(dictionary.validate(), true);
});

test("codepoint collation orders supplementary characters after BMP characters", () => {
  const codeUnit = new LcpTree<number>();
  const codePoint = new LcpTree<number>({
    collation: "codepoint",
  });
  for (const dictionary of [codeUnit, codePoint]) {
    dictionary.set("😀a", 1).set("😀b", 2).set("\uFFFD", 3).set("a", 4);
    assert.equal(dictionary.validate(), true);
  }
  assert.deepEqual([...codeUnit.keys()], ["a", "😀a", "😀b", "\uFFFD"]);
  assert.deepEqual([...codePoint.keys()], ["a", "\uFFFD", "😀a", "😀b"]);
  assert.equal(codeUnit.lcp("😀a", "😀b"), 2);
  assert.equal(codePoint.lcp("😀a", "😀b"), 1);
  assert.equal(codeUnit.lcp("😀a", "😀a"), 3);
  assert.equal(codePoint.lcp("😀a", "😀a"), 2);
});

test("surrogate-half prefixes follow the selected collation", () => {
  const codeUnit = new LcpTree<number>();
  codeUnit.set("😀a", 1).set("😀b", 2).set("\uD800x", 3);
  assert.deepEqual(
    [...codeUnit.prefixRange("\uD83D")].map(([key]) => key),
    ["😀a", "😀b"],
  );
  assert.deepEqual(
    [...codeUnit.prefixRange("\uD800")].map(([key]) => key),
    ["\uD800x"],
  );

  const codePoint = new LcpTree<number>({ collation: "codepoint" });
  codePoint.set("😀a", 1).set("😀b", 2).set("\uD800x", 3);
  assert.deepEqual(
    [...codePoint.prefixRange("\uD83D")].map(([key]) => key),
    [],
  );
  assert.deepEqual(
    [...codePoint.prefixRange("😀")].map(([key]) => key),
    ["😀a", "😀b"],
  );
});

test("long shared prefixes keep searches linear in the key length", () => {
  const shared = "x".repeat(1_000);
  const dictionary = new LcpTree<number>();
  for (let index = 0; index < 1_024; index++) {
    dictionary.set(shared + String.fromCharCode(0x100 + index), index);
  }
  const query = shared + String.fromCharCode(0x100 + 512);
  dictionary.resetComparisonCounter();
  for (let repeat = 0; repeat < 100; repeat++) {
    assert.equal(dictionary.get(query), 512);
  }
  const perSearch = dictionary.characterComparisons / 100;
  assert.ok(
    perSearch <= 4 * (query.length + Math.log2(1_024) + 1),
    `expected a linear number of comparisons, observed ${perSearch}`,
  );
});

test("set without a value stores the key", () => {
  const dictionary = new LcpTree<string>();
  dictionary.set("alpha").set("beta");
  assert.equal(dictionary.get("alpha"), "alpha");
  assert.deepEqual([...dictionary], [
    ["alpha", "alpha"],
    ["beta", "beta"],
  ]);
});

test("argument validation and missing-key errors", () => {
  for (const factory of factories) {
    const dictionary = factory.create();
    assert.throws(() => dictionary.get(1 as never), TypeError);
    assert.throws(() => dictionary.set("a", undefined as never), TypeError);
    assert.throws(() => dictionary.at(0.5), TypeError);
    assert.throws(() => dictionary.range("a", "b", { lo: "bad" as never }), TypeError);
    assert.throws(() => dictionary.range("a", "b", { hi: "bad" as never }), TypeError);
    dictionary.set("a", 1).set("ab", 2);
    assert.throws(() => dictionary.lcp("a", "missing"), RangeError);
    assert.throws(() => dictionary.lcp("missing", "a"), RangeError);
    assert.equal(dictionary.at(-1), undefined);
    assert.equal(dictionary.at(2), undefined);
  }
  assert.throws(() => new LcpTree({ collation: "bad" as never }), TypeError);
  assert.throws(() => new StringBTree({ blockSize: 1 }), RangeError);
  assert.throws(() => new StringBTree({ blockSize: 2.5 }), TypeError);
  assert.throws(() => new StringBTree({ collation: "bad" as never }), TypeError);
});

test("live iterators are invalidated by mutation", () => {
  for (const factory of factories) {
    const dictionary = factory.create();
    dictionary.set("a", 1).set("b", 2);
    const iterator = dictionary[Symbol.iterator]();
    iterator.next();
    dictionary.set("c", 3);
    assert.throws(() => iterator.next(), ConcurrentModificationError);

    const prefixIterator = dictionary.prefixRange("");
    prefixIterator.next();
    dictionary.delete("a");
    assert.throws(() => prefixIterator.next(), ConcurrentModificationError);
  }
});

test("serialization round trips and rejects malformed payloads", () => {
  for (const factory of factories) {
    for (const collation of ["codeunit", "codepoint"] as const) {
      const dictionary = factory.create(collation);
      dictionary
        .set("", 0)
        .set("alpha", 1)
        .set("alphabet", 2)
        .set("😀", 3)
        .set("\uFFFD", 4);
      const json = dictionary.serialize();
      const record = JSON.parse(json) as {
        type?: unknown;
        version?: unknown;
        collation?: unknown;
      };
      assert.equal(record.version, 1);
      assert.equal(record.collation, collation);
      assert.equal(
        record.type,
        factory.name === "LcpTree" ? "LcpTree" : "StringBTree",
      );

      if (factory.name === "LcpTree") {
        const restored = LcpTree.deserialize<number>(json);
        assert.deepEqual(restored.toArray(), dictionary.toArray());
        assert.equal(restored.collation, collation);
        assert.equal(restored.validate(), true);
        assert.equal(restored.lcp("alpha", "alphabet"), 5);
        assert.throws(
          () => LcpTree.deserialize<number>({ type: "LcpTree", version: 2, entries: [] }),
          TypeError,
        );
        assert.throws(
          () =>
            LcpTree.deserialize<number>({
              type: "LcpTree",
              version: 1,
              entries: [["a"]],
            }),
          TypeError,
        );
        assert.throws(
          () =>
            LcpTree.deserialize<number>({
              type: "LcpTree",
              version: 1,
              entries: [
                ["b", 1],
                ["a", 2],
              ],
            }),
          TypeError,
        );
      } else {
        const restored = StringBTree.deserialize<number>(json);
        assert.deepEqual(restored.toArray(), dictionary.toArray());
        assert.equal(restored.collation, collation);
        assert.equal(restored.blockSize, 4);
        assert.equal(restored.validate(), true);
        assert.equal(restored.lcp("alpha", "alphabet"), 5);
        assert.throws(
          () =>
            StringBTree.deserialize<number>({
              type: "StringBTree",
              version: 1,
              entries: [[1, 1]],
            }),
          TypeError,
        );
        assert.throws(
          () =>
            StringBTree.deserialize<number>({
              type: "StringBTree",
              version: 1,
              entries: [
                ["b", 1],
                ["a", 2],
              ],
            }),
          TypeError,
        );
      }
    }
  }
});

test("validate detects a corrupted LCP", () => {
  const dictionary = new LcpTree<number>();
  dictionary.set("a", 1).set("ab", 2).set("abc", 3);
  const root = (dictionary as unknown as { _root: { gap: number } })._root;
  root.gap = 99;
  assert.notEqual(dictionary.validate(), true);
});

test("StringBTree reports block transfers within the height bound", () => {
  const dictionary = new StringBTree<number>({ blockSize: 8 });
  for (let index = 0; index < 500; index++) {
    dictionary.set(`key-${index.toString().padStart(4, "0")}`, index);
  }
  assert.equal(dictionary.validate(), true);
  const height = dictionary.height;
  dictionary.resetCounters();
  for (let index = 0; index < 100; index++) {
    assert.equal(dictionary.get(`key-${(index * 4).toString().padStart(4, "0")}`), index * 4);
  }
  assert.ok(dictionary.reads > 0);
  assert.equal(dictionary.transfers, dictionary.blockTransfers);
  assert.ok(
    dictionary.reads / 100 <= height + 2,
    `expected at most ${height + 2} reads per lookup`,
  );

  dictionary.resetCounters();
  dictionary.set("key-9999", 9999);
  assert.ok(dictionary.writes > 0);
  assert.equal(dictionary.delete("key-9999"), true);
  assert.equal(dictionary.validate(), true);
});
