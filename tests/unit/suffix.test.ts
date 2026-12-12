import test from "node:test";
import assert from "node:assert/strict";
import {
  ConcurrentModificationError,
  FMIndex,
  LCPArray,
  SuffixArray,
  SuffixTree,
  WaveletTree,
} from "../../src/index.ts";
import type { StringIndex } from "../../src/core/index.ts";
import type {
  SuffixArrayOptions,
  SuffixIndex,
  SuffixOptions,
} from "../../src/suffix/index.ts";

interface SuffixVariant {
  readonly name: string;
  readonly type: string;
  create(text: string, options?: SuffixOptions): SuffixIndex;
  deserialize(json: unknown, options?: SuffixOptions): SuffixIndex;
}

const variants: SuffixVariant[] = [
  {
    name: "SuffixArray (SA-IS)",
    type: "SuffixArray",
    create: (text, options) => new SuffixArray(text, options),
    deserialize: (json, options) => SuffixArray.deserialize(json, options),
  },
  {
    name: "SuffixArray (prefix doubling)",
    type: "SuffixArray",
    create: (text, options) =>
      new SuffixArray(text, { ...options, algorithm: "doubling" }),
    deserialize: (json, options) => SuffixArray.deserialize(json, options),
  },
  {
    name: "SuffixTree",
    type: "SuffixTree",
    create: (text, options) => new SuffixTree(text, options),
    deserialize: (json, options) => SuffixTree.deserialize(json, options),
  },
  {
    name: "LCPArray",
    type: "LCPArray",
    create: (text, options) => new LCPArray(text, options),
    deserialize: (json, options) => LCPArray.deserialize(json, options),
  },
  {
    name: "FMIndex",
    type: "FMIndex",
    create: (text, options) => new FMIndex(text, options),
    deserialize: (json, options) => FMIndex.deserialize(json, options),
  },
];

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

const ALPHABET = ["a", "b", "c", "0", "1", "é", "😀"];

function randomString(
  random: () => number,
  maximum: number,
  alphabet: readonly string[],
): string {
  const length = Math.floor(random() * (maximum + 1));
  let text = "";
  for (let index = 0; index < length; index++) {
    text += alphabet[Math.floor(random() * alphabet.length)] as string;
  }
  return text;
}

function randomText(random: () => number, maximum = 36): string {
  return randomString(random, maximum, ALPHABET);
}

function randomPeriodicText(random: () => number, maximum = 40): string {
  const symbols = ["a", "b", "c", "0", "1"];
  const periodLength = 1 + Math.floor(random() * 5);
  let period = "";
  for (let index = 0; index < periodLength; index++) {
    period += symbols[Math.floor(random() * symbols.length)] as string;
  }
  const length = Math.floor(random() * (maximum + 1));
  let text = "";
  while (text.length < length) {
    text += period;
  }
  return text.slice(0, length);
}

interface AdversarialCorpus {
  readonly name: string;
  readonly alphabet: readonly string[];
  readonly options?: SuffixOptions;
  generate(random: () => number): string;
}

const ADVERSARIAL_CORPORA: readonly AdversarialCorpus[] = [
  {
    name: "single-character",
    alphabet: ["a"],
    generate: (random) => randomString(random, 40, ["a"]),
  },
  {
    name: "binary",
    alphabet: ["0", "1"],
    options: { alphabet: "binary" },
    generate: (random) => randomString(random, 40, ["0", "1"]),
  },
  {
    name: "ASCII",
    alphabet: ["a", "Z", "0", " ", "~", "!"],
    options: { alphabet: "ascii" },
    generate: (random) => randomString(random, 40, ["a", "Z", "0", " ", "~", "!"]),
  },
  {
    name: "periodic",
    alphabet: ["a", "b", "c", "0", "1"],
    generate: (random) => randomPeriodicText(random, 40),
  },
];

function bruteSuffixArray(text: string): number[] {
  const starts = Array.from({ length: text.length }, (_, index) => index);
  starts.sort((left, right) =>
    text.slice(left) < text.slice(right)
      ? -1
      : text.slice(left) > text.slice(right)
        ? 1
        : 0,
  );
  return starts;
}

function bruteSearch(text: string, pattern: string): number[] {
  const positions: number[] = [];
  for (let start = 0; start + pattern.length <= text.length; start++) {
    if (text.startsWith(pattern, start)) {
      positions.push(start);
    }
  }
  return positions;
}

function directLcp(text: string, left: number, right: number): number {
  let length = 0;
  while (
    left + length < text.length &&
    right + length < text.length &&
    text[left + length] === text[right + length]
  ) {
    length++;
  }
  return length;
}

function bruteLongestRepeatedSubstring(text: string): {
  start: number;
  length: number;
} {
  let longest = 0;
  let earliest = 0;
  for (let left = 0; left < text.length; left++) {
    for (let right = left + 1; right < text.length; right++) {
      const length = directLcp(text, left, right);
      if (length > longest || (length === longest && length > 0 && left < earliest)) {
        longest = length;
        earliest = left;
      }
    }
  }
  return { start: longest === 0 ? 0 : earliest, length: longest };
}

function bruteLongestCommonSubstring(
  first: string,
  second: string,
): { startA: number; startB: number; length: number } {
  let best = 0;
  let startA = 0;
  let startB = 0;
  for (let left = 0; left < first.length; left++) {
    for (let right = 0; right < second.length; right++) {
      const length = commonPrefix(first, left, second, right);
      if (
        length > best ||
        (length === best &&
          length > 0 &&
          (left < startA || (left === startA && right < startB)))
      ) {
        best = length;
        startA = left;
        startB = right;
      }
    }
  }
  return { startA, startB, length: best };
}

function commonPrefix(
  first: string,
  firstStart: number,
  second: string,
  secondStart: number,
): number {
  let length = 0;
  while (
    firstStart + length < first.length &&
    secondStart + length < second.length &&
    first[firstStart + length] === second[secondStart + length]
  ) {
    length++;
  }
  return length;
}

function inverseBwt(last: string, primaryIndex: number): string {
  const length = last.length;
  const characters = [...new Set(last)].sort();
  const totals = new Map<string, number>();
  let total = 0;
  for (const character of characters) {
    totals.set(character, total);
    for (const candidate of last) {
      if (candidate === character) {
        total++;
      }
    }
  }
  const occurrence = new Int32Array(length);
  const seen = new Map<string, number>();
  for (let index = 0; index < length; index++) {
    const character = last[index] as string;
    const count = seen.get(character) ?? 0;
    occurrence[index] = count;
    seen.set(character, count + 1);
  }
  const output = new Array<string>(length);
  let row = primaryIndex;
  for (let index = length - 1; index >= 0; index--) {
    const character = last[row] as string;
    output[index] = character;
    row = (totals.get(character) as number) + (occurrence[row] as number);
  }
  return output.join("");
}

test("suffix arrays match brute-force sorting on randomized texts", () => {
  const random = seeded(0x5a11);
  for (let round = 0; round < 160; round++) {
    const text = randomText(random);
    const expected = bruteSuffixArray(text);
    for (const variant of variants) {
      const index = variant.create(text);
      assert.deepEqual(
        Array.from(index.suffixArray()),
        expected,
        `${variant.name} suffix array for ${JSON.stringify(text)}`,
      );
      assert.equal(index.validate(), true, `${variant.name} validate`);
      assert.equal(index.textLength, text.length);
      assert.equal(index.size, text.length);
      assert.deepEqual(index.toArray(), expected);
      assert.deepEqual([...index], expected);
    }
  }
});

test("search, count, and contains match a brute-force scanner", () => {
  const random = seeded(0x5ea2);
  for (let round = 0; round < 120; round++) {
    const text = randomText(random, 30);
    const patterns = [randomText(random, 6)];
    for (let index = 0; index < 5; index++) {
      const start = Math.floor(random() * (text.length + 1));
      const end = Math.min(text.length, start + Math.floor(random() * 7));
      patterns.push(text.slice(start, end));
    }
    for (const variant of variants) {
      const index = variant.create(text);
      for (const pattern of patterns) {
        if (pattern.length === 0) {
          assert.throws(() => index.search(pattern), RangeError);
          assert.throws(() => index.count(pattern), RangeError);
          assert.throws(() => index.contains(pattern), RangeError);
          continue;
        }
        const expected = bruteSearch(text, pattern);
        assert.deepEqual(
          index.search(pattern),
          expected,
          `${variant.name} search(${JSON.stringify(pattern)}) in ${JSON.stringify(text)}`,
        );
        assert.equal(
          index.count(pattern),
          expected.length,
          `${variant.name} count(${JSON.stringify(pattern)})`,
        );
        assert.equal(
          index.contains(pattern),
          expected.length > 0,
          `${variant.name} contains(${JSON.stringify(pattern)})`,
        );
      }
    }
  }
});

test("suffix indexes match brute force on adversarial alphabets", () => {
  for (let corpusIndex = 0; corpusIndex < ADVERSARIAL_CORPORA.length; corpusIndex++) {
    const corpus = ADVERSARIAL_CORPORA[corpusIndex] as AdversarialCorpus;
    const random = seeded(0xad00 + corpusIndex);
    for (let round = 0; round < 50; round++) {
      const text = corpus.generate(random);
      const expectedSuffixArray = bruteSuffixArray(text);
      const patterns: string[] = [];
      for (let index = 0; index < 3; index++) {
        const start = Math.floor(random() * (text.length + 1));
        const end = Math.min(text.length, start + Math.floor(random() * 7));
        patterns.push(text.slice(start, end));
      }
      patterns.push(randomString(random, 6, corpus.alphabet));

      for (const variant of variants) {
        const index = variant.create(text, corpus.options);
        assert.deepEqual(
          Array.from(index.suffixArray()),
          expectedSuffixArray,
          `${variant.name} ${corpus.name} suffix array for ${JSON.stringify(text)}`,
        );
        assert.equal(index.validate(), true);

        for (const pattern of patterns) {
          if (pattern.length === 0) {
            assert.throws(() => index.search(pattern), RangeError);
            continue;
          }
          const expected = bruteSearch(text, pattern);
          assert.deepEqual(
            index.search(pattern),
            expected,
            `${variant.name} ${corpus.name} search(${JSON.stringify(pattern)})`,
          );
          assert.equal(index.count(pattern), expected.length);
          assert.equal(index.contains(pattern), expected.length > 0);
        }

        const lcp = index.lcpArray();
        for (let row = 1; row < expectedSuffixArray.length; row++) {
          assert.equal(
            lcp[row],
            commonPrefix(
              text,
              expectedSuffixArray[row - 1] as number,
              text,
              expectedSuffixArray[row] as number,
            ),
          );
        }
        for (let left = 0; left < text.length; left++) {
          for (let right = 0; right < text.length; right++) {
            assert.equal(index.lcp(left, right), directLcp(text, left, right));
          }
        }
        assert.deepEqual(
          index.longestRepeatedSubstring(),
          bruteLongestRepeatedSubstring(text),
          `${variant.name} ${corpus.name} repeat`,
        );
        const transform = index.bwt();
        assert.equal(
          inverseBwt(transform.last, transform.primaryIndex),
          `${text}\0`,
          `${variant.name} ${corpus.name} BWT`,
        );
      }
    }
  }
});

test("LCP arrays and lcp(i, j) match direct comparison", () => {
  const random = seeded(0x1c4b);
  for (let round = 0; round < 100; round++) {
    const text = randomText(random, 24);
    for (const variant of variants) {
      const index = variant.create(text);
      const suffixArray = index.suffixArray();
      const lcp = index.lcpArray();
      if (suffixArray.length > 0) {
        assert.equal(lcp[0], 0);
      }
      for (let row = 1; row < suffixArray.length; row++) {
        assert.equal(
          lcp[row],
          commonPrefix(
            text,
            suffixArray[row - 1] as number,
            text,
            suffixArray[row] as number,
          ),
        );
      }
      for (let left = 0; left < text.length; left++) {
        for (let right = 0; right < text.length; right++) {
          assert.equal(
            index.lcp(left, right),
            directLcp(text, left, right),
            `${variant.name} lcp(${left}, ${right}) in ${JSON.stringify(text)}`,
          );
        }
      }
    }
  }

  const index = new SuffixArray("mississippi");
  assert.throws(() => index.lcp(-1, 0), RangeError);
  assert.throws(() => index.lcp(0, 11), RangeError);
  assert.throws(() => index.lcp(0.5, 1), TypeError);
  assert.equal(index.lcp(3, 3), 8);
  assert.throws(() => new SuffixArray("").lcp(0, 0), RangeError);
});

test("longestRepeatedSubstring matches brute force with leftmost ties", () => {
  const random = seeded(0x2e9f);
  for (let round = 0; round < 120; round++) {
    const text = randomText(random, 26);
    const expected = bruteLongestRepeatedSubstring(text);
    for (const variant of variants) {
      const index = variant.create(text);
      const actual = index.longestRepeatedSubstring();
      assert.equal(actual.length, expected.length, `${variant.name} repeat length`);
      if (expected.length > 0) {
        assert.equal(actual.start, expected.start, `${variant.name} repeat start`);
        assert.equal(
          text.slice(actual.start, actual.start + actual.length),
          text.slice(expected.start, expected.start + expected.length),
        );
      } else {
        assert.deepEqual(actual, { start: 0, length: 0 });
      }
    }
  }
});

test("longestCommonSubstring matches brute force", () => {
  const random = seeded(0x7c31);
  for (let round = 0; round < 180; round++) {
    const first = randomText(random, 20);
    const second = randomText(random, 20);
    const expected = bruteLongestCommonSubstring(first, second);
    for (const variant of variants) {
      const actual = variant
        .create(first)
        .longestCommonSubstring(variant.create(second));
      assert.deepEqual(
        actual,
        expected,
        `${variant.name} LCS for ${JSON.stringify(first)} and ${JSON.stringify(second)}`,
      );
      if (expected.length > 0) {
        assert.equal(
          first.slice(actual.startA, actual.startA + actual.length),
          second.slice(actual.startB, actual.startB + actual.length),
        );
      }
    }
  }

  const first = new SuffixArray("abcabcx");
  assert.deepEqual(first.longestCommonSubstring(new SuffixArray("xabcabcz")), {
    startA: 0,
    startB: 1,
    length: 6,
  });
  assert.deepEqual(first.longestCommonSubstring(first), {
    startA: 0,
    startB: 0,
    length: 7,
  });
});

test("longestCommonSubstring falls back for indexes without text", () => {
  const text = "mississippi";
  const otherText = "issippi";
  const other = {
    textLength: otherText.length,
    contains: (pattern: string) => otherText.includes(pattern),
    search: (pattern: string) => bruteSearch(otherText, pattern),
  } as unknown as StringIndex;
  const actual = new SuffixArray(text).longestCommonSubstring(other);
  const expected = bruteLongestCommonSubstring(text, otherText);
  assert.equal(actual.length, expected.length);
  assert.equal(
    text.slice(actual.startA, actual.startA + actual.length),
    otherText.slice(actual.startB, actual.startB + actual.length),
  );
});

test("BWT inversion recovers the text and terminator", () => {
  const random = seeded(0xb07);
  for (let round = 0; round < 80; round++) {
    const text = randomText(random, 24);
    for (const variant of variants) {
      const index = variant.create(text);
      const transform = index.bwt();
      assert.equal(transform.last.length, text.length + 1);
      assert.equal(
        inverseBwt(transform.last, transform.primaryIndex),
        `${text}\0`,
        `${variant.name} BWT for ${JSON.stringify(text)}`,
      );
    }
  }
  assert.deepEqual(new SuffixArray("").bwt(), {
    last: "\0",
    primaryIndex: 0,
  });
  assert.deepEqual(new SuffixArray("banana").bwt(), {
    last: "annb\0aa",
    primaryIndex: 4,
  });
});

test("FM-index backward search agrees with brute force and detects corruption", () => {
  const text = "mississippi";
  const index = new FMIndex(text);
  assert.equal(index.validate(), true);
  for (const pattern of ["issi", "s", "mississippi", "ipp", "zz"]) {
    const expected = bruteSearch(text, pattern);
    assert.deepEqual(index.search(pattern), expected, pattern);
    assert.equal(index.count(pattern), expected.length, pattern);
    assert.equal(index.contains(pattern), expected.length > 0, pattern);
  }
  assert.throws(() => index.search(""), RangeError);
  assert.deepEqual(index.search("\0"), []);
  assert.deepEqual(index.search("issi\0"), []);

  const custom = new FMIndex("banana", { terminator: "~" });
  assert.equal(custom.validate(), true);
  const transform = custom.bwt();
  assert.equal(inverseBwt(transform.last, transform.primaryIndex), "banana~");
  assert.deepEqual(custom.search("ana"), [1, 3]);

  const cumulative = new FMIndex("banana");
  (cumulative as unknown as { cumulative: Int32Array }).cumulative[0] = 99;
  assert.notEqual(cumulative.validate(), true);

  const samples = new FMIndex("banana");
  (samples as unknown as { sampleValues: Int32Array }).sampleValues[0] = 99;
  assert.notEqual(samples.validate(), true);

  const primary = new FMIndex("banana");
  (primary as unknown as { primaryIndex: number }).primaryIndex = 99;
  assert.notEqual(primary.validate(), true);

  const wavelet = new FMIndex("banana");
  (wavelet as unknown as { wavelet: WaveletTree }).wavelet =
    WaveletTree.fromSequence([0, 1, 2, 3, 0, 1, 2], 4);
  assert.notEqual(wavelet.validate(), true);
});

test("serialization round-trips every structure", () => {
  for (const variant of variants) {
    const index = variant.create("mississippi");
    const json = index.serialize();
    const parsed = JSON.parse(json) as { type: string; version: number };
    assert.equal(parsed.type, variant.type);
    assert.equal(parsed.version, 1);

    const restored = variant.deserialize(json);
    assert.equal(restored.text, "mississippi");
    assert.deepEqual(restored.toArray(), index.toArray());
    assert.deepEqual(restored.lcpArray(), index.lcpArray());
    assert.deepEqual(restored.search("issi"), [1, 4]);
    assert.equal(restored.validate(), true);

    const fromObject = variant.deserialize(parsed);
    assert.deepEqual(fromObject.toArray(), index.toArray());

    const empty = variant.create("");
    assert.deepEqual(variant.deserialize(empty.serialize()).toArray(), []);
  }

  const doubling = new SuffixArray("banana", { algorithm: "doubling" });
  const restored = SuffixArray.deserialize(doubling.serialize());
  assert.equal(restored.algorithm, "doubling");
  assert.deepEqual(restored.toArray(), doubling.toArray());

  for (const variant of variants) {
    const index = variant.create("abc");
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({ type: variant.type, version: 99, text: "abc" }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({ type: variant.type, version: 1, text: 42 }),
        ),
      TypeError,
    );
    assert.throws(
      () =>
        variant.deserialize(
          JSON.stringify({
            type: variant.type,
            version: 1,
            text: "abc",
            options: { alphabet: "klingon" },
          }),
        ),
      TypeError,
    );
    assert.throws(() => variant.deserialize(index.serialize().slice(0, 4)), TypeError);
  }
  assert.throws(
    () =>
      SuffixArray.deserialize(
        JSON.stringify({
          type: "SuffixArray",
          version: 1,
          text: "abc",
          algorithm: "quick",
        }),
      ),
    TypeError,
  );
});

test("clear resets to an empty index and live iterators fail fast", () => {
  for (const variant of variants) {
    const index = variant.create("banana");
    const iterator = index[Symbol.iterator]();
    assert.deepEqual(iterator.next(), { done: false, value: 5 });
    index.clear();
    assert.throws(() => iterator.next(), ConcurrentModificationError);
    assert.equal(index.textLength, 0);
    assert.equal(index.size, 0);
    assert.equal(index.isEmpty(), true);
    assert.deepEqual(index.toArray(), []);
    assert.deepEqual(index.suffixArray(), new Int32Array(0));
    assert.deepEqual(index.lcpArray(), new Int32Array(0));
    assert.deepEqual(index.search("a"), []);
    assert.equal(index.count("a"), 0);
    assert.equal(index.contains("a"), false);
    assert.deepEqual(index.longestRepeatedSubstring(), { start: 0, length: 0 });
    assert.equal(index.validate(), true);
  }
});

test("alphabet and terminator options are enforced", () => {
  const binary = new SuffixArray("010110", { alphabet: "binary" });
  assert.deepEqual(binary.search("101"), [1]);
  assert.equal(binary.validate(), true);
  assert.throws(() => binary.search("2"), RangeError);
  assert.throws(() => new SuffixArray("012", { alphabet: "binary" }), RangeError);

  const ascii = new SuffixTree("café", { alphabet: "unicode" });
  assert.deepEqual(ascii.search("af"), [1]);
  assert.throws(() => new SuffixTree("café", { alphabet: "ascii" }), RangeError);

  const custom = new LCPArray("abracadabra", { terminator: "$" });
  assert.equal(custom.validate(), true);
  assert.equal(custom.bwt().last.includes("$"), true);
  assert.throws(
    () => new SuffixArray("a$b", { terminator: "$" }),
    RangeError,
  );
  assert.throws(() => new SuffixArray("ab", { terminator: "$$" }), RangeError);
  assert.throws(
    () => new SuffixArray("ab", { terminator: 7 as never }),
    TypeError,
  );
  assert.throws(
    () => new SuffixArray("ab", { alphabet: "klingon" as never }),
    TypeError,
  );
  assert.throws(
    () => new SuffixArray("ab", { algorithm: "quick" as never }),
    TypeError,
  );
  assert.throws(
    () => new SuffixArray(42 as never),
    TypeError,
  );
  assert.throws(
    () => new SuffixArray("abc", null as never),
    TypeError,
  );
  assert.throws(() => new SuffixArray("abc").search(42 as never), TypeError);
});

test("suffixArray and lcpArray return fresh copies", () => {
  const index = new SuffixArray("banana");
  const suffixArray = index.suffixArray();
  const lcpArray = index.lcpArray();
  suffixArray[0] = 99;
  lcpArray[0] = 99;
  assert.notEqual(index.suffixArray()[0], 99);
  assert.equal(index.lcpArray()[0], 0);
  assert.equal(index.validate(), true);
});

test("validate detects corrupted arrays and trees", () => {
  const misordered = new SuffixArray("banana");
  const misorderedState = misordered as unknown as {
    suffixArrayValues: Int32Array;
  };
  const first = misorderedState.suffixArrayValues[0] as number;
  misorderedState.suffixArrayValues[0] = misorderedState.suffixArrayValues[1] as number;
  misorderedState.suffixArrayValues[1] = first;
  assert.notEqual(misordered.validate(), true);

  const repeated = new SuffixArray("banana");
  const repeatedState = repeated as unknown as {
    suffixArrayValues: Int32Array;
  };
  repeatedState.suffixArrayValues[0] = repeatedState.suffixArrayValues[1] as number;
  assert.notEqual(repeated.validate(), true);

  const inconsistent = new SuffixArray("banana");
  const inconsistentState = inconsistent as unknown as { lcpValues: Int32Array };
  inconsistentState.lcpValues[1] = 99;
  assert.notEqual(inconsistent.validate(), true);

  const tree = new SuffixTree("banana");
  const treeState = tree as unknown as {
    root: { children: Map<number, { start: number }> };
  };
  const key = treeState.root.children.keys().next().value as number;
  const child = treeState.root.children.get(key);
  assert.ok(child);
  treeState.root.children.set(-1, child);
  assert.notEqual(tree.validate(), true);

  const leafTree = new SuffixTree("banana");
  const leafTreeState = leafTree as unknown as {
    root: { children: Map<number, { leaf: boolean; leafStart: number }> };
  };
  const stack = [...leafTreeState.root.children.values()];
  let broken = false;
  while (stack.length > 0) {
    const node = stack.pop();
    assert.ok(node);
    if (node.leaf) {
      node.leafStart = 99;
      broken = true;
      break;
    }
    stack.push(...(node as unknown as { children: Map<number, typeof node> }).children.values());
  }
  assert.equal(broken, true);
  assert.notEqual(leafTree.validate(), true);
});

test("validate stays linear on repetitive text", () => {
  const index = new SuffixArray("a".repeat(40_000));
  assert.equal(index.validate(), true);
});

test("base validate checks the cached size, rank values, and lazily built RMQ", () => {
  for (const variant of variants) {
    const size = variant.create("mississippi");
    (size as unknown as { _size: number })._size = 3;
    assert.notEqual(size.validate(), true, `${variant.name} cached size`);
  }

  const rank = new SuffixArray("banana");
  (rank as unknown as { rankValues: Int32Array }).rankValues[0] = 99;
  assert.notEqual(rank.validate(), true);

  const rmq = new SuffixArray("banana");
  const before = rmq as unknown as { rmqTable: Int32Array[] };
  assert.equal(before.rmqTable.length, 0, "RMQ is built lazily");
  assert.equal(rmq.validate(), true);
  const table = before.rmqTable;
  assert.ok(table.length > 1);
  (table[1] as Int32Array)[0] = 999;
  assert.notEqual(rmq.validate(), true);
});

interface DebugSuffixNode {
  leaf: boolean;
  start: number;
  end: number;
  suffixLink: DebugSuffixNode | null;
  children: Map<number, DebugSuffixNode>;
}

function collectSuffixNodes(tree: SuffixTree): DebugSuffixNode[] {
  const root = (tree as unknown as { root: DebugSuffixNode }).root;
  const nodes: DebugSuffixNode[] = [];
  const stack: DebugSuffixNode[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as DebugSuffixNode;
    nodes.push(node);
    if (!node.leaf) {
      stack.push(...node.children.values());
    }
  }
  return nodes;
}

test("SuffixTree validate checks suffix links and edge-label content", () => {
  const links = new SuffixTree("banana");
  const root = (links as unknown as { root: DebugSuffixNode }).root;
  for (const node of collectSuffixNodes(links)) {
    if (node !== root && !node.leaf) {
      node.suffixLink = root;
    }
  }
  assert.notEqual(links.validate(), true);

  const labels = new SuffixTree("mississippi");
  const state = labels as unknown as {
    codes: Int32Array;
    root: DebugSuffixNode;
  };
  const target = collectSuffixNodes(labels).find(
    (node) =>
      node !== state.root && !node.leaf && node.end - node.start + 1 >= 2,
  );
  assert.ok(target);
  const length = target.end - target.start + 1;
  let relabelled = false;
  for (let start = 0; start + length <= state.codes.length; start++) {
    if (
      start !== target.start &&
      state.codes[start] === state.codes[target.start] &&
      state.codes[start + 1] !== state.codes[target.start + 1]
    ) {
      target.start = start;
      target.end = start + length - 1;
      relabelled = true;
      break;
    }
  }
  assert.equal(relabelled, true);
  assert.notEqual(labels.validate(), true);
});

test("longestCommonSubstring returns the earliest pair on ties", () => {
  for (const variant of variants) {
    assert.deepEqual(
      variant.create("aa").longestCommonSubstring(variant.create("a")),
      { startA: 0, startB: 0, length: 1 },
      `${variant.name} tie`,
    );
    assert.deepEqual(
      variant.create("aaa").longestCommonSubstring(variant.create("aa")),
      { startA: 0, startB: 0, length: 2 },
      `${variant.name} longer tie`,
    );
  }

  const other = {
    textLength: 1,
    contains: (pattern: string) => "a".includes(pattern),
    search: (pattern: string) => (pattern === "a" ? [0] : []),
  } as unknown as StringIndex;
  assert.deepEqual(new SuffixArray("aa").longestCommonSubstring(other), {
    startA: 0,
    startB: 0,
    length: 1,
  });
});

test("the longestCommonSubstring fallback tolerates alphabet RangeErrors", () => {
  const other = {
    textLength: 3,
    contains: (pattern: string) => {
      if (/[^\x00-\x7f]/.test(pattern)) {
        throw new RangeError("pattern must be ASCII");
      }
      return "abc".includes(pattern);
    },
    search: (pattern: string) => {
      if (/[^\x00-\x7f]/.test(pattern)) {
        throw new RangeError("pattern must be ASCII");
      }
      return bruteSearch("abc", pattern);
    },
  } as unknown as StringIndex;
  assert.deepEqual(new SuffixArray("😀a").longestCommonSubstring(other), {
    startA: 2,
    startB: 0,
    length: 1,
  });
});

test("BWT places a non-smallest terminator in lexicographic order", () => {
  for (const [text, terminator] of [
    ["hello world", "$"],
    ["abc", "~"],
    ["abc", "$"],
  ] as const) {
    const index = new SuffixArray(text, { terminator });
    const transform = index.bwt();
    assert.equal(transform.last.length, text.length + 1);
    assert.equal(
      inverseBwt(transform.last, transform.primaryIndex),
      `${text}${terminator}`,
      `${JSON.stringify(text)} with ${JSON.stringify(terminator)}`,
    );
    assert.equal(index.validate(), true);
  }
});

test("malformed suffix payloads throw TypeError and check the algorithm", () => {
  for (const variant of variants) {
    assert.throws(
      () =>
        variant.deserialize({
          type: variant.type,
          version: 1,
          text: "a$b",
          options: { terminator: "$" },
        }),
      TypeError,
      `${variant.name} terminator in text`,
    );
    assert.throws(
      () =>
        variant.deserialize({
          type: variant.type,
          version: 1,
          text: "abc",
          options: { alphabet: "binary" },
        }),
      TypeError,
      `${variant.name} alphabet`,
    );
    assert.throws(
      () =>
        variant.deserialize({
          type: variant.type,
          version: 1,
          text: "abc",
          options: { terminator: "$$" },
        }),
      TypeError,
      `${variant.name} terminator length`,
    );
  }

  assert.throws(
    () =>
      LCPArray.deserialize({
        type: "LCPArray",
        version: 1,
        text: "abc",
        algorithm: "quick",
      }),
    TypeError,
  );
  assert.throws(
    () =>
      LCPArray.deserialize({
        type: "LCPArray",
        version: 1,
        text: "abc",
        algorithm: "doubling",
      }),
    TypeError,
  );
});
