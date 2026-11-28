import test from "node:test";
import assert from "node:assert/strict";
import {
  AhoCorasick,
  CompressedTrie,
  ConcurrentModificationError,
  DoubleArrayTrie,
  PatriciaTrie,
  StandardTrie,
  TernarySearchTrie,
  UnsupportedError,
} from "../../src/index.ts";
import type {
  PatternMatch,
  Trie,
  TrieOptions,
} from "../../src/tries/index.ts";

interface TrieVariant {
  readonly name: string;
  readonly type: string;
  create(options?: TrieOptions): Trie<string>;
  deserialize(json: unknown, options?: TrieOptions): Trie<string>;
}

const variants: TrieVariant[] = [
  {
    name: "StandardTrie",
    type: "StandardTrie",
    create: (options) => new StandardTrie<string>(options),
    deserialize: (json, options) => StandardTrie.deserialize<string>(json, options),
  },
  {
    name: "CompressedTrie",
    type: "CompressedTrie",
    create: (options) => new CompressedTrie<string>(options),
    deserialize: (json, options) => CompressedTrie.deserialize<string>(json, options),
  },
  {
    name: "PatriciaTrie",
    type: "PatriciaTrie",
    create: (options) => new PatriciaTrie<string>(options),
    deserialize: (json, options) => PatriciaTrie.deserialize<string>(json, options),
  },
  {
    name: "TernarySearchTrie",
    type: "TernarySearchTrie",
    create: (options) => new TernarySearchTrie<string>(options),
    deserialize: (json, options) =>
      TernarySearchTrie.deserialize<string>(json, options),
  },
  {
    name: "DoubleArrayTrie",
    type: "DoubleArrayTrie",
    create: (options) => new DoubleArrayTrie<string>(options),
    deserialize: (json, options) =>
      DoubleArrayTrie.deserialize<string>(json, options),
  },
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

const KEY_ALPHABET = ["a", "b", "c", "0", "1", "é", "😀"];

function randomKey(
  random: () => number,
  maximum = 8,
  alphabet: readonly string[] = KEY_ALPHABET,
): string {
  const length = Math.floor(random() * (maximum + 1));
  let key = "";
  for (let index = 0; index < length; index++) {
    key += alphabet[Math.floor(random() * alphabet.length)] as string;
  }
  return key;
}

function sortedEntries(
  model: ReadonlyMap<string, string>,
  prefix = "",
): Array<[string, string]> {
  return [...model.entries()]
    .filter(([key]) => key.startsWith(prefix))
    .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
}

function bruteLongestPrefix(
  model: ReadonlyMap<string, string>,
  query: string,
): [string, string] | undefined {
  for (let length = query.length; length >= 0; length--) {
    const candidate = query.slice(0, length);
    const value = model.get(candidate);
    if (value !== undefined) {
      return [candidate, value];
    }
  }
  return undefined;
}

function assertTrieMatches(
  trie: Trie<string>,
  model: ReadonlyMap<string, string>,
): void {
  assert.equal(trie.size, model.size);
  assert.equal(trie.isEmpty(), model.size === 0);
  assert.deepEqual(trie.toArray(), sortedEntries(model));
  assert.equal(trie.validate(), true);
}

function runRandomizedDictionary(
  variant: TrieVariant,
  options: TrieOptions | undefined,
  alphabet: readonly string[],
  seed: number,
  steps: number,
  maximum: number,
): void {
  const random = seeded(seed);
  const trie = variant.create(options);
  const model = new Map<string, string>();

  for (let step = 0; step < steps; step++) {
    const key = randomKey(random, maximum, alphabet);
    const operation = random();
    if (operation < 0.55) {
      const value = `v${step}`;
      trie.set(key, value);
      model.set(key, value);
      assert.equal(trie.validate(), true, `${variant.name} invalid after set`);
    } else if (operation < 0.8) {
      const expected = model.delete(key);
      assert.equal(trie.delete(key), expected, `${variant.name} delete ${key}`);
      assert.equal(trie.validate(), true, `${variant.name} invalid after delete`);
    } else if (operation < 0.9) {
      assert.equal(trie.get(key), model.get(key), `${variant.name} get ${key}`);
      assert.equal(trie.has(key), model.has(key), `${variant.name} has ${key}`);
    } else {
      const prefix = randomKey(random, 4, alphabet);
      assert.deepEqual(
        [...trie.keys(prefix)],
        sortedEntries(model, prefix).map((entry) => entry[0]),
        `${variant.name} keys(${JSON.stringify(prefix)})`,
      );
      assert.deepEqual(
        [...trie.entries(prefix)],
        sortedEntries(model, prefix),
        `${variant.name} entries(${JSON.stringify(prefix)})`,
      );
      assert.deepEqual(
        [...trie.values(prefix)],
        sortedEntries(model, prefix).map((entry) => entry[1]),
        `${variant.name} values(${JSON.stringify(prefix)})`,
      );
    }
    const query = key + randomKey(random, 3, alphabet);
    assert.deepEqual(
      trie.longestPrefix(query),
      bruteLongestPrefix(model, query),
      `${variant.name} longestPrefix(${JSON.stringify(query)})`,
    );
    assert.equal(
      trie.startsWith(key),
      sortedEntries(model, key).length > 0,
      `${variant.name} startsWith(${JSON.stringify(key)})`,
    );
    assertTrieMatches(trie, model);
  }
}

test("every trie matches a reference Map on randomized operations", () => {
  for (const variant of variants) {
    runRandomizedDictionary(variant, undefined, KEY_ALPHABET, 0xc0ffee, 1200, 8);
  }
});

test("tries match a Map on single-character, binary, and ASCII alphabets", () => {
  const cases: ReadonlyArray<{
    name: string;
    alphabet: readonly string[];
    options?: TrieOptions;
    maximum: number;
  }> = [
    { name: "single-character", alphabet: ["a"], maximum: 20 },
    {
      name: "binary",
      alphabet: ["0", "1"],
      options: { alphabet: "binary" },
      maximum: 12,
    },
    {
      name: "ASCII",
      alphabet: ["a", "Z", "0", " ", "~"],
      options: { alphabet: "ascii" },
      maximum: 12,
    },
  ];
  for (let caseIndex = 0; caseIndex < cases.length; caseIndex++) {
    const testCase = cases[caseIndex] as (typeof cases)[number];
    for (const variant of variants) {
      runRandomizedDictionary(
        variant,
        testCase.options,
        testCase.alphabet,
        0xad00 + caseIndex,
        700,
        testCase.maximum,
      );
    }
  }
});

test("tries store empty strings, shared prefixes, and Unicode keys", () => {
  const entries: Array<[string, string]> = [
    ["", "root"],
    ["a", "a"],
    ["ab", "ab"],
    ["abc", "abc"],
    ["abcd", "abcd"],
    ["abd", "abd"],
    ["b", "b"],
    ["😀", "emoji"],
    ["😀x", "emoji-x"],
    ["é", "accent"],
    ["éé", "double-accent"],
  ];
  for (const variant of variants) {
    const trie = variant.create();
    for (const [key, value] of entries) {
      trie.set(key, value);
    }
    const model = new Map(entries);
    assertTrieMatches(trie, model);
    assert.deepEqual([...trie.keys("ab")], ["ab", "abc", "abcd", "abd"]);
    assert.deepEqual([...trie.keys("")], sortedEntries(model).map((entry) => entry[0]));
    assert.equal(trie.get(""), "root");
    assert.equal(trie.get("😀x"), "emoji-x");
    assert.equal(trie.get("😀y"), undefined);
    assert.equal(trie.startsWith("abc"), true);
    assert.equal(trie.startsWith("abe"), false);
    assert.equal(trie.startsWith(""), true);
    assert.deepEqual(trie.longestPrefix("abcdef"), ["abcd", "abcd"]);
    assert.deepEqual(trie.longestPrefix(""), ["", "root"]);
  }
});

test("longestPrefix and startsWith match a linear scan", () => {
  for (const variant of variants) {
    const random = seeded(0x5eed);
    const trie = variant.create();
    const model = new Map<string, string>();
    for (let step = 0; step < 900; step++) {
      const key = randomKey(random);
      if (random() < 0.75) {
        trie.set(key, key);
        model.set(key, key);
      } else {
        trie.delete(key);
        model.delete(key);
      }
      const query = randomKey(random, 10);
      assert.deepEqual(
        trie.longestPrefix(query),
        bruteLongestPrefix(model, query),
        `${variant.name} longestPrefix(${JSON.stringify(query)})`,
      );
      const startsWith = [...model.keys()].some((stored) => stored.startsWith(query));
      assert.equal(
        trie.startsWith(query),
        startsWith,
        `${variant.name} startsWith(${JSON.stringify(query)})`,
      );
    }
  }
});

test("delete reports misses, prunes, and survives a full drain", () => {
  for (const variant of variants) {
    const trie = variant.create();
    trie.set("car", "1").set("cart", "2").set("cat", "3").set("dog", "4");
    assert.equal(trie.delete("ca"), false);
    assert.equal(trie.delete("cart"), true);
    assert.equal(trie.delete("cart"), false);
    assert.deepEqual([...trie.keys()], ["car", "cat", "dog"]);
    assert.equal(trie.validate(), true);
    trie.delete("car");
    trie.delete("cat");
    trie.delete("dog");
    assert.equal(trie.size, 0);
    assert.equal(trie.isEmpty(), true);
    assert.deepEqual([...trie.keys()], []);
    assert.equal(trie.startsWith(""), false);
    assert.equal(trie.longestPrefix("car"), undefined);
    assert.equal(trie.validate(), true);
  }
});

test("case folding and alphabet options are enforced", () => {
  for (const variant of variants) {
    const trie = variant.create({ caseSensitive: false });
    trie.set("Car", "sedan").set("CART", "wagon");
    assert.equal(trie.get("car"), "sedan");
    assert.equal(trie.get("cart"), "wagon");
    assert.equal(trie.has("CAR"), true);
    assert.deepEqual([...trie.keys("car")], ["car", "cart"]);
    assert.equal(trie.delete("CAR"), true);
    assert.equal(trie.has("Car"), false);
    assert.equal(trie.validate(), true);

    const binary = variant.create({ alphabet: "binary" });
    binary.set("0101", "ok");
    assert.equal(binary.get("0101"), "ok");
    assert.throws(() => binary.set("012", "bad"), RangeError);

    const ascii = variant.create({ alphabet: "ascii" });
    assert.throws(() => ascii.set("café", "bad"), RangeError);

    assert.throws(() => variant.create({ alphabet: "klingon" as never }), TypeError);
    assert.throws(
      () => variant.create({ caseSensitive: "no" as never }),
      TypeError,
    );
    assert.throws(() => trie.set(42 as never, "x"), TypeError);
    assert.throws(() => trie.set("x", undefined as never), TypeError);
  }
});

test("serialization round-trips entries and normalization options", () => {
  for (const variant of variants) {
    const trie = variant.create({ caseSensitive: false });
    trie.set("Alpha", "1").set("alpine", "2").set("Beta", "3").set("", "0");
    const json = trie.serialize();
    const parsed = JSON.parse(json) as { type: string; version: number };
    assert.equal(parsed.type, variant.type);
    assert.equal(parsed.version, 1);

    const restored = variant.deserialize(json);
    assert.equal(restored.caseSensitive, false);
    assert.deepEqual(restored.toArray(), trie.toArray());
    assert.equal(restored.validate(), true);
    assert.equal(restored.get("ALPHA"), "1");

    const fromObject = variant.deserialize(parsed);
    assert.deepEqual(fromObject.toArray(), trie.toArray());

    const empty = variant.create();
    assert.deepEqual(variant.deserialize(empty.serialize()).toArray(), []);

    assert.throws(
      () => variant.deserialize(JSON.stringify({ ...parsed, version: 99 })),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            entries: [["a", 1], ["a", 2]],
          }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize({
          type: variant.type,
          version: 1,
          entries: [["a", undefined]],
        }),
      TypeError,
    );
  }
});

test("live iterators fail fast after mutation and clear resets the trie", () => {
  for (const variant of variants) {
    const trie = variant.create();
    trie.set("a", "1").set("b", "2");
    const iterator = trie.keys();
    assert.deepEqual(iterator.next(), { done: false, value: "a" });
    trie.set("c", "3");
    assert.throws(() => iterator.next(), ConcurrentModificationError);

    const entries = [...trie.entries()];
    assert.deepEqual(entries, [
      ["a", "1"],
      ["b", "2"],
      ["c", "3"],
    ]);
    trie.clear();
    assert.equal(trie.size, 0);
    assert.equal(trie.validate(), true);
    assert.deepEqual(trie.toArray(), []);
  }
});

test("validate detects corruption in representative tries", () => {
  const standard = new StandardTrie<string>();
  standard.set("ab", "value");
  const standardRoot = (
    standard as unknown as {
      root: { children: Map<string, { children: Map<string, { value: unknown }> }> };
    }
  ).root;
  const bNode = standardRoot.children.get("a")?.children.get("b");
  assert.ok(bNode);
  bNode.value = undefined;
  assert.notEqual(standard.validate(), true);

  const compressed = new CompressedTrie<string>();
  compressed.set("ab", "value");
  const compressedRoot = (
    compressed as unknown as {
      root: {
        children: Map<string, { label: string; value: unknown }>;
      };
    }
  ).root;
  const aNode = compressedRoot.children.get("a");
  assert.ok(aNode);
  aNode.label = "zz";
  assert.notEqual(compressed.validate(), true);

  const patricia = new PatriciaTrie<string>();
  patricia.set("ab", "value");
  const patriciaRoot = (
    patricia as unknown as { root: { value: unknown } }
  ).root;
  patriciaRoot.value = undefined;
  assert.notEqual(patricia.validate(), true);

  const ternary = new TernarySearchTrie<string>();
  ternary.set("a", "value");
  const ternaryRoot = (
    ternary as unknown as { root: { value: unknown } }
  ).root;
  ternaryRoot.value = undefined;
  assert.notEqual(ternary.validate(), true);

  const doubleArray = new DoubleArrayTrie<string>();
  doubleArray.set("ab", "value");
  const doubleArrayState = (
    doubleArray as unknown as { terminal: boolean[] }
  ).terminal;
  doubleArrayState.fill(false);
  assert.notEqual(doubleArray.validate(), true);
});

function bruteMatches(
  patterns: ReadonlyArray<{ pattern: string; value: number }>,
  text: string,
): PatternMatch<number>[] {
  const matches: Array<{ match: PatternMatch<number>; order: number }> = [];
  for (let start = 0; start <= text.length; start++) {
    for (let order = 0; order < patterns.length; order++) {
      const { pattern, value } = patterns[order] as {
        pattern: string;
        value: number;
      };
      if (text.startsWith(pattern, start)) {
        matches.push({
          match: { start, end: start + pattern.length, value },
          order,
        });
      }
    }
  }
  matches.sort(
    (a, b) =>
      a.match.start - b.match.start ||
      a.match.end -
        a.match.start -
        (b.match.end - b.match.start) ||
      a.order - b.order,
  );
  return matches.map((entry) => entry.match);
}

test("AhoCorasick reports overlapping matches in the documented order", () => {
  const automaton = new AhoCorasick<string>();
  automaton.add("he", "he").add("she", "she").add("hers", "hers");
  assert.throws(() => automaton.search("ushers"), UnsupportedError);
  automaton.build();
  assert.deepEqual(automaton.search("ushers"), [
    { start: 1, end: 4, value: "she" },
    { start: 2, end: 4, value: "he" },
    { start: 2, end: 6, value: "hers" },
  ]);
  assert.equal(automaton.validate(), true);
  assert.deepEqual(automaton.toArray(), [
    ["he", "he"],
    ["hers", "hers"],
    ["she", "she"],
  ]);

  automaton.add("us", "us");
  assert.throws(() => automaton.search("ushers"), UnsupportedError);
  automaton.build();
  assert.deepEqual(automaton.search("ushers")[0], {
    start: 0,
    end: 2,
    value: "us",
  });
});

test("AhoCorasick matches a brute-force scan on randomized inputs", () => {
  const corpora: ReadonlyArray<{
    name: string;
    alphabet: readonly string[];
    options?: TrieOptions;
    rounds: number;
  }> = [
    { name: "abc", alphabet: ["a", "b", "c"], rounds: 100 },
    { name: "single-character", alphabet: ["a"], rounds: 60 },
    {
      name: "binary",
      alphabet: ["0", "1"],
      options: { alphabet: "binary" },
      rounds: 60,
    },
    {
      name: "ASCII",
      alphabet: ["a", "Z", "0", " ", "~"],
      options: { alphabet: "ascii" },
      rounds: 60,
    },
  ];
  for (let corpusIndex = 0; corpusIndex < corpora.length; corpusIndex++) {
    const corpus = corpora[corpusIndex] as (typeof corpora)[number];
    const random = seeded(0xacac + corpusIndex);
    for (let round = 0; round < corpus.rounds; round++) {
      const automaton = new AhoCorasick<number>(corpus.options);
      const patterns: Array<{ pattern: string; value: number }> = [];
      const count = 1 + Math.floor(random() * 8);
      for (let index = 0; index < count; index++) {
        const length = Math.floor(random() * 5);
        let pattern = "";
        for (let position = 0; position < length; position++) {
          pattern += corpus.alphabet[
            Math.floor(random() * corpus.alphabet.length)
          ] as string;
        }
        automaton.add(pattern, index);
        patterns.push({ pattern, value: index });
      }
      automaton.build();
      const textLength = Math.floor(random() * 30);
      let text = "";
      for (let position = 0; position < textLength; position++) {
        text += corpus.alphabet[
          Math.floor(random() * corpus.alphabet.length)
        ] as string;
      }
      assert.deepEqual(
        automaton.search(text),
        bruteMatches(patterns, text),
        `${corpus.name} round ${round}`,
      );
      assert.equal(automaton.validate(), true);
    }
  }
});

test("AhoCorasick handles empty patterns, case folding, and alphabets", () => {
  const empty = new AhoCorasick<string>();
  empty.add("", "empty").add("a", "a").build();
  assert.deepEqual(empty.search("aa"), [
    { start: 0, end: 0, value: "empty" },
    { start: 0, end: 1, value: "a" },
    { start: 1, end: 1, value: "empty" },
    { start: 1, end: 2, value: "a" },
    { start: 2, end: 2, value: "empty" },
  ]);

  const folded = new AhoCorasick<string>({ caseSensitive: false });
  folded.add("He", "he").add("SHE", "she").build();
  assert.deepEqual(folded.search("usHERs"), [
    { start: 1, end: 4, value: "she" },
    { start: 2, end: 4, value: "he" },
  ]);

  const binary = new AhoCorasick<string>({ alphabet: "binary" });
  assert.throws(() => binary.add("012", "bad"), RangeError);
  binary.add("01", "ok").build();
  assert.throws(() => binary.search("210"), RangeError);
  assert.deepEqual(binary.search("0101"), [
    { start: 0, end: 2, value: "ok" },
    { start: 2, end: 4, value: "ok" },
  ]);
});

test("AhoCorasick serializes duplicates, rebuilds, and validates links", () => {
  const automaton = new AhoCorasick<string>();
  automaton.add("a", "first").add("a", "second").add("ab", "third").build();
  const restored = AhoCorasick.deserialize<string>(automaton.serialize());
  assert.deepEqual(restored.toArray(), automaton.toArray());
  assert.deepEqual(restored.search("ab"), automaton.search("ab"));
  assert.equal(restored.validate(), true);

  const corrupted = new AhoCorasick<string>();
  corrupted.add("abc", "x").build();
  (
    corrupted as unknown as { root: { fail: unknown } }
  ).root.fail = null;
  assert.notEqual(corrupted.validate(), true);

  corrupted.clear();
  assert.equal(corrupted.size, 0);
  assert.equal(corrupted.validate(), true);
  corrupted.build();
  assert.deepEqual(corrupted.search("abc"), []);
  assert.throws(() => automaton.search(42 as never), TypeError);
});

test("deep keys do not recurse through any trie", () => {
  const long = "ab".repeat(5000);
  for (const variant of variants) {
    const trie = variant.create();
    trie.set(long, "long");
    assert.deepEqual([...trie.keys()], [long], `${variant.name} deep keys`);
    assert.equal(trie.get(long), "long", `${variant.name} deep get`);
    assert.equal(trie.validate(), true, `${variant.name} deep validate`);
    assert.equal(trie.serialize().includes(long), true);
    assert.equal(trie.delete(long), true, `${variant.name} deep delete`);
    assert.equal(trie.size, 0);
    assert.equal(trie.validate(), true);
  }
});

test("compressed and Patricia tries handle deep chains iteratively", () => {
  const compressed = new CompressedTrie<number>();
  for (let index = 1; index <= 4000; index++) {
    compressed.set("a".repeat(index), index);
  }
  assert.equal(compressed.validate(), true);
  assert.deepEqual([...compressed.keys()].slice(0, 2), ["a", "aa"]);
  assert.equal(compressed.delete("a".repeat(4000)), true);
  assert.equal(compressed.validate(), true);

  const patricia = new PatriciaTrie<number>();
  for (let index = 1; index <= 5000; index++) {
    patricia.set("a".repeat(index), index);
  }
  assert.equal(patricia.size, 5000);
  assert.equal(patricia.validate(), true);
  assert.equal(patricia.get("a".repeat(5000)), 5000);
});

test("an empty PatriciaTrie still validates arguments and the alphabet", () => {
  const empty = new PatriciaTrie<string>({ alphabet: "binary" });
  assert.throws(() => empty.get(5 as never), TypeError);
  assert.throws(() => empty.delete(5 as never), TypeError);
  assert.throws(() => empty.get("2"), RangeError);
  assert.throws(() => empty.delete("2"), RangeError);
  assert.throws(() => empty.startsWith(5 as never), TypeError);
});

test("AhoCorasick validates the text type before the build state", () => {
  const automaton = new AhoCorasick<string>();
  assert.throws(() => automaton.search(42 as never), TypeError);
  automaton.add("a", "a");
  assert.throws(() => automaton.search(42 as never), TypeError);
});

test("serialized payloads report alphabet violations as TypeError", () => {
  for (const variant of variants) {
    assert.throws(
      () =>
        variant.deserialize({
          type: variant.type,
          version: 1,
          options: { alphabet: "binary" },
          entries: [["02", "bad"]],
        }),
      TypeError,
      `${variant.name} payload alphabet`,
    );
  }
  assert.throws(
    () =>
      AhoCorasick.deserialize({
        type: "AhoCorasick",
        version: 1,
        options: { alphabet: "binary" },
        entries: [["02", "bad"]],
      }),
    TypeError,
  );
});

test("deserialize ignores undefined option overrides", () => {
  for (const variant of variants) {
    const binary = variant.create({ alphabet: "binary" });
    binary.set("01", "x");
    const restored = variant.deserialize(binary.serialize(), {
      alphabet: undefined,
      caseSensitive: undefined,
    });
    assert.equal(restored.alphabet, "binary", `${variant.name} alphabet`);
    assert.equal(restored.caseSensitive, true);
    assert.equal(restored.get("01"), "x");
  }

  const automaton = new AhoCorasick<string>({ alphabet: "binary" });
  automaton.add("01", "x").build();
  const restored = AhoCorasick.deserialize<string>(automaton.serialize(), {
    alphabet: undefined,
    caseSensitive: undefined,
  });
  assert.equal(restored.alphabet, "binary");
  assert.deepEqual(restored.search("0101"), automaton.search("0101"));
});

test("case folding is consistent across tries and AhoCorasick", () => {
  for (const variant of variants) {
    const trie = variant.create({ caseSensitive: false });
    trie.set("ΑΣΒ", "greek");
    assert.deepEqual([...trie.keys("ΑΣ")], ["ασβ"], `${variant.name} sigma`);
    trie.set("\u{10400}", "astral");
    assert.equal(trie.get("\u{10428}"), "astral", `${variant.name} astral`);
    trie.set("\u212A", "kelvin");
    assert.equal(trie.get("k"), "kelvin", `${variant.name} kelvin`);
    trie.set("\u0130", "dotted");
    assert.equal(trie.get("\u0130"), "dotted");
    assert.equal(trie.get("i\u0307"), undefined, `${variant.name} dotted I`);
    assert.equal(trie.validate(), true);

    const ascii = variant.create({ alphabet: "ascii", caseSensitive: false });
    ascii.set("\u212A", "kelvin");
    assert.equal(ascii.get("k"), "kelvin", `${variant.name} ASCII kelvin`);
    assert.equal(ascii.validate(), true);
  }

  const automaton = new AhoCorasick<string>({ caseSensitive: false });
  automaton.add("ΑΣ", "greek").add("\u{10400}", "astral").add("\u212A", "kelvin");
  automaton.build();
  assert.deepEqual(automaton.search("ΑΣΒ"), [
    { start: 0, end: 2, value: "greek" },
  ]);
  assert.deepEqual(automaton.search("\u{10428}"), [
    { start: 0, end: 2, value: "astral" },
  ]);
  assert.deepEqual(automaton.search("k"), [{ start: 0, end: 1, value: "kelvin" }]);

  const dotted = new AhoCorasick<string>({ caseSensitive: false });
  dotted.add("\u0130", "dotted").build();
  assert.deepEqual(dotted.search("\u0130"), [
    { start: 0, end: 1, value: "dotted" },
  ]);
  assert.deepEqual(dotted.search("i\u0307"), []);

  const ascii = new AhoCorasick<string>({
    alphabet: "ascii",
    caseSensitive: false,
  });
  ascii.add("\u212A", "kelvin").build();
  assert.deepEqual(ascii.search("k"), [{ start: 0, end: 1, value: "kelvin" }]);
  assert.deepEqual(ascii.search("\u212A"), [
    { start: 0, end: 1, value: "kelvin" },
  ]);
});

test("DoubleArrayTrie reuses freed slots without growing the free list", () => {
  const trie = new DoubleArrayTrie<string>();
  for (let step = 0; step < 5000; step++) {
    trie.set("ab", "x");
    trie.delete("ab");
  }
  const state = trie as unknown as {
    check: number[];
    freeList: number[];
  };
  assert.ok(
    state.freeList.length <= state.check.length,
    `free list ${state.freeList.length} exceeds ${state.check.length} slots`,
  );
  for (let index = 0; index < 1000; index++) {
    trie.set(`z${index}`, "y");
  }
  assert.equal(trie.validate(), true);
});

test("TernarySearchTrie deletion removes dead nodes", () => {
  const pivot = new TernarySearchTrie<string>();
  pivot.set("b", "b").set("a", "a").set("c", "c");
  assert.equal(pivot.delete("b"), true);
  assert.deepEqual([...pivot.keys()], ["a", "c"]);
  assert.equal(pivot.validate(), true);
  const root = (pivot as unknown as { root: { char: string } | null }).root;
  assert.ok(root);
  assert.notEqual(root.char, "b", "the valueless pivot must be restructured away");

  const trie = new TernarySearchTrie<string>();
  trie.set("ab", "1").set("ac", "2").set("b", "3");
  assert.equal(trie.delete("ab"), true);
  assert.equal(trie.delete("ac"), true);
  assert.equal(trie.validate(), true);
  assert.deepEqual([...trie.keys()], ["b"]);
  assert.equal(trie.delete("b"), true);
  assert.equal(
    (trie as unknown as { root: unknown }).root,
    null,
    "a fully drained trie must have no root",
  );
  assert.equal(trie.validate(), true);
});
