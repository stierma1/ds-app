import test from "node:test";
import assert from "node:assert/strict";

import {
  BoyerMoore,
  BoyerMooreHorspool,
  failureFunction,
  indexOf,
  KnuthMorrisPratt,
  RabinKarp,
  ShiftOr,
  Sunday,
  TwoWay,
  zArray,
  ZMatcher,
} from "../../src/index.ts";
import type { MatcherOptions, PatternMatcher } from "../../src/index.ts";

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

function units(value: string, alphabet: string): string[] {
  if (alphabet === "unicode") {
    return Array.from(value);
  }
  const result: string[] = new Array(value.length);
  for (let index = 0; index < value.length; index++) {
    result[index] = value.charAt(index);
  }
  return result;
}

function fold(unit: string, caseSensitive: boolean): string {
  if (caseSensitive) {
    return unit;
  }
  const folded = unit.toLowerCase();
  return folded.length === unit.length ? folded : unit;
}

function referenceMatches(
  text: string,
  pattern: string,
  options: MatcherOptions = {},
  from = 0,
): number[] {
  const alphabet = options.alphabet ?? "unicode";
  const caseSensitive = options.caseSensitive ?? true;
  const overlapping = options.overlapping ?? true;
  const textUnits = units(text, alphabet);
  const patternKeys = units(pattern, alphabet).map((unit) =>
    fold(unit, caseSensitive));
  const textKeys = textUnits.map((unit) => fold(unit, caseSensitive));
  const found: number[] = [];
  let nextAllowed = 0;
  for (let start = from; start + patternKeys.length <= textKeys.length; start++) {
    let equal = true;
    for (let index = 0; index < patternKeys.length; index++) {
      if (patternKeys[index] !== textKeys[start + index]) {
        equal = false;
        break;
      }
    }
    if (!equal) {
      continue;
    }
    if (!overlapping && start < nextAllowed) {
      continue;
    }
    found.push(start);
    nextAllowed = start + patternKeys.length;
  }
  return found;
}

type MatcherFactory = (pattern: string, options?: MatcherOptions) => PatternMatcher;

const MATCHERS: ReadonlyArray<{ name: string; create: MatcherFactory }> = [
  { name: "KnuthMorrisPratt", create: (p, o) => new KnuthMorrisPratt(p, o) },
  { name: "BoyerMoore", create: (p, o) => new BoyerMoore(p, o) },
  { name: "BoyerMooreHorspool", create: (p, o) => new BoyerMooreHorspool(p, o) },
  { name: "Sunday", create: (p, o) => new Sunday(p, o) },
  { name: "RabinKarp", create: (p, o) => new RabinKarp(p, o) },
  { name: "ZMatcher", create: (p, o) => new ZMatcher(p, o) },
  { name: "ShiftOr", create: (p, o) => new ShiftOr(p, o) },
  { name: "TwoWay", create: (p, o) => new TwoWay(p, o) },
];

function expectAgreement(
  matcher: PatternMatcher,
  text: string,
  options: MatcherOptions,
  from: number,
  label: string,
): void {
  const expected = referenceMatches(text, matcher.pattern, options, from);
  assert.deepEqual(matcher.search(text, from), expected, `${label} search`);
  assert.equal(matcher.first(text, from), expected[0] ?? -1, `${label} first`);
  assert.equal(matcher.count(text, from), expected.length, `${label} count`);
  assert.deepEqual([...matcher.matches(text, from)], expected, `${label} matches`);
  assert.equal(matcher.validate(), true, `${label} validate`);
}

test("documented examples match", () => {
  const bm = new BoyerMoore("needle");
  assert.equal(bm.first("haystack with a needle in it"), 16);
  assert.deepEqual(bm.search("needle needle"), [0, 7]);
  assert.equal(bm.validate(), true);

  const kmp = new KnuthMorrisPratt("aa");
  assert.deepEqual(kmp.search("aaaa"), [0, 1, 2]);
  assert.equal(kmp.count("aaaa"), 3);
  assert.equal(kmp.validate(), true);
});

test("exported table builders and indexOf follow their contracts", () => {
  assert.deepEqual([...zArray("aabxaa")], [0, 1, 0, 0, 2, 1]);
  assert.deepEqual([...zArray("")], []);
  assert.deepEqual([...failureFunction("ababaca")], [0, 0, 1, 2, 3, 0, 1]);
  assert.deepEqual([...failureFunction("")], []);

  assert.equal(indexOf("haystack with a needle", "needle"), 16);
  assert.equal(indexOf("aaaa", "aa", 1), 1);
  assert.equal(indexOf("aaaa", "aa", 4), -1);
  assert.equal(indexOf("abc", "z"), -1);
  assert.throws(() => indexOf("abc", ""), RangeError);
  assert.throws(() => indexOf("abc", "a", -1), RangeError);
});

test("every matcher agrees with a naive scanner on random and adversarial texts", () => {
  const random = seeded(0x35_0001);
  const alphabets = [
    { alphabet: "unicode", symbols: ["a", "b", "c", "A", "B", "é", "😀"] },
    { alphabet: "ascii", symbols: ["a", "b", "c", "A", "B", " ", "_"] },
    { alphabet: "binary", symbols: ["0", "1"] },
  ] as const;

  for (const group of alphabets) {
    for (let trial = 0; trial < 26; trial++) {
      const caseSensitive = random() < 0.5;
      const overlapping = random() < 0.5;
      const options: MatcherOptions = {
        alphabet: group.alphabet,
        caseSensitive,
        overlapping,
      };
      const patternLength = randomInt(random, 1, 9);
      const textLength = randomInt(random, 0, 90);
      let pattern = "";
      for (let index = 0; index < patternLength; index++) {
        pattern += group.symbols[randomInt(random, 0, group.symbols.length - 1)];
      }
      let text = "";
      for (let index = 0; index < textLength; index++) {
        text += group.symbols[randomInt(random, 0, group.symbols.length - 1)];
      }
      if (trial % 4 === 0) {
        text = pattern.repeat(randomInt(random, 1, 5));
      }
      const from = randomInt(random, 0, text.length + 2);
      for (const matcher of MATCHERS) {
        expectAgreement(
          matcher.create(pattern, options),
          text,
          options,
          from,
          `${matcher.name} alphabet=${group.alphabet} trial=${trial}`,
        );
      }
    }
  }
});

test("adversarial periodic patterns exercise every matcher", () => {
  const texts = ["a".repeat(80), "ab".repeat(50), "aba".repeat(40), "abc".repeat(30)];
  const patterns = ["a", "aa", "aba", "abab", "abcabc", "aaaab", "abacaba"];
  for (const text of texts) {
    for (const pattern of patterns) {
      for (const overlapping of [true, false]) {
        const options: MatcherOptions = { overlapping };
        for (const matcher of MATCHERS) {
          expectAgreement(
            matcher.create(pattern, options),
            text,
            options,
            0,
            `${matcher.name} pattern=${pattern}`,
          );
        }
      }
    }
  }
});

test("Unicode mode reports code-point offsets across surrogate pairs", () => {
  const text = "😀a😀a😀a";
  const pattern = "😀a";
  const options: MatcherOptions = { alphabet: "unicode" };
  for (const matcher of MATCHERS) {
    const instance = matcher.create(pattern, options);
    assert.deepEqual(instance.search(text), [0, 2, 4], matcher.name);
    assert.equal(instance.first(text, 3), 4, matcher.name);
    assert.equal(instance.validate(), true, matcher.name);
  }
});

test("non-overlapping mode reports the leftmost non-overlapping set", () => {
  const options: MatcherOptions = { overlapping: false };
  for (const matcher of MATCHERS) {
    assert.deepEqual(
      matcher.create("aa", options).search("aaaa"),
      [0, 2],
      matcher.name,
    );
    assert.deepEqual(
      matcher.create("aba", options).search("ababa"),
      [0],
      matcher.name,
    );
    assert.deepEqual(
      matcher.create("aa", { overlapping: true }).search("aaaa"),
      [0, 1, 2],
      matcher.name,
    );
  }
});

test("from offsets and lazy iteration are respected", () => {
  for (const matcher of MATCHERS) {
    const instance = matcher.create("aa");
    assert.deepEqual(instance.search("aaaa", 1), [1, 2], matcher.name);
    assert.equal(instance.first("aaaa", 2), 2, matcher.name);
    assert.equal(instance.first("aaaa", 3), -1, matcher.name);
    assert.equal(instance.count("aaaa", 2), 1, matcher.name);
    const iterator = instance.matches("aaaa");
    assert.deepEqual(iterator.next(), { done: false, value: 0 }, matcher.name);
    assert.deepEqual(iterator.next(), { done: false, value: 1 }, matcher.name);
  }
});

test("case folding and alphabet gates apply", () => {
  for (const matcher of MATCHERS) {
    const instance = matcher.create("NeEdLe", { caseSensitive: false });
    assert.deepEqual(instance.search("a NEEDLE here"), [2], matcher.name);
    assert.deepEqual(instance.search("needle NEEDLE"), [0, 7], matcher.name);
  }
  assert.throws(() => new KnuthMorrisPratt("2", { alphabet: "binary" }), RangeError);
  assert.throws(
    () => new BoyerMoore("a", { alphabet: "ascii" }).search("é"),
    RangeError,
  );
});

test("constructor and argument validation", () => {
  for (const matcher of MATCHERS) {
    assert.throws(() => matcher.create(""), RangeError, matcher.name);
    assert.throws(
      () => matcher.create("a", { alphabet: "utf8" } as never),
      TypeError,
      matcher.name,
    );
    assert.throws(
      () => matcher.create("a", { caseSensitive: "yes" } as never),
      TypeError,
      matcher.name,
    );
    const instance = matcher.create("a");
    assert.throws(() => instance.search(42 as never), TypeError, matcher.name);
    assert.throws(() => instance.search("a", 1.5), TypeError, matcher.name);
    assert.throws(() => instance.search("a", -1), RangeError, matcher.name);
  }
});

test("Rabin-Karp searches many patterns in one pass", () => {
  const text = "abababa";
  const all = RabinKarp.multi(text, ["aba", "bab", "xyz", "aba"]);
  assert.deepEqual([...all.keys()], ["aba", "bab", "xyz"]);
  assert.deepEqual(all.get("aba"), [0, 2, 4]);
  assert.deepEqual(all.get("bab"), [1, 3]);
  assert.deepEqual(all.get("xyz"), []);

  const nonOverlapping = RabinKarp.multi(text, ["aba"], { overlapping: false });
  assert.deepEqual(nonOverlapping.get("aba"), [0, 4]);

  const binary = RabinKarp.multi("010101", ["01", "10"], { alphabet: "binary" });
  assert.deepEqual(binary.get("01"), [0, 2, 4]);
  assert.deepEqual(binary.get("10"), [1, 3]);
  assert.deepEqual([...RabinKarp.multi(text, []).keys()], []);
  assert.throws(() => RabinKarp.multi(text, [""]), RangeError);
});

test("Shift-Or handles patterns longer than one 32-bit word", () => {
  const random = seeded(0x35_0002);
  const pattern = Array.from({ length: 75 }, () =>
    random() < 0.5 ? "a" : "b").join("");
  const middle = pattern.slice(10, 60);
  const text = `zz${middle}${pattern}yy${pattern.slice(0, 40)}`;
  for (const overlapping of [true, false]) {
    const options: MatcherOptions = { overlapping };
    const instance = new ShiftOr(pattern, options);
    expectAgreement(instance, text, options, 0, "ShiftOr multiword");
  }
  assert.equal(new ShiftOr(pattern).validate(), true);
});

test("Shift-Or approximate matching stays within the edit bound", () => {
  const matcher = new ShiftOr("abc");
  assert.deepEqual(matcher.approximate("abxabc", 1), [0, 3]);
  assert.deepEqual(matcher.approximate("abxabc", 0), matcher.search("abxabc"));
  assert.deepEqual(ShiftOr.approximate("abc", "abxabc", 1), [0, 3]);
  assert.throws(() => matcher.approximate("abc", -1), RangeError);
  assert.throws(() => matcher.approximate("abc", 1.5), TypeError);

  const random = seeded(0x35_0003);
  for (let trial = 0; trial < 20; trial++) {
    let text = "";
    for (let index = 0; index < 24; index++) {
      text += "abc"[randomInt(random, 0, 2)];
    }
    const pattern = "abc";
    const k = randomInt(random, 0, 2);
    const found = new ShiftOr(pattern).approximate(text, k);
    for (const start of found) {
      let best = Number.POSITIVE_INFINITY;
      for (let end = start; end <= text.length; end++) {
        best = Math.min(best, editDistance(pattern, text.slice(start, end)));
      }
      assert.ok(best <= k, `trial ${trial}: start ${start} has distance ${best}`);
    }
    if (k === 0) {
      assert.deepEqual(found, new ShiftOr(pattern).search(text));
    }
  }
});

function editDistance(left: string, right: string): number {
  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let i = 1; i <= left.length; i++) {
    const current = [i];
    for (let j = 1; j <= right.length; j++) {
      current[j] = Math.min(
        (previous[j] as number) + 1,
        (current[j - 1] as number) + 1,
        (previous[j - 1] as number) + (left[i - 1] === right[j - 1] ? 0 : 1),
      );
    }
    previous = current;
  }
  return previous[right.length] as number;
}

test("validate detects corrupted matcher tables", () => {
  const kmp = new KnuthMorrisPratt("ababaca");
  (kmp as unknown as { failure: Int32Array }).failure[3] = 99;
  assert.notEqual(kmp.validate(), true);

  const bm = new BoyerMoore("ababaca");
  (bm as unknown as { goodSuffix: Int32Array }).goodSuffix[2] = 99;
  assert.notEqual(bm.validate(), true);

  const rk = new RabinKarp("ababaca");
  (rk as unknown as { patternHash: number }).patternHash = 123;
  assert.notEqual(rk.validate(), true);

  const shift = new ShiftOr("ababaca");
  (shift as unknown as { masks: Uint32Array[] }).masks[0][0] = 0;
  assert.notEqual(shift.validate(), true);

  const twoWay = new TwoWay("ababaca");
  (twoWay as unknown as { period: number }).period = 99;
  assert.notEqual(twoWay.validate(), true);

  const z = new ZMatcher("ababaca");
  (z as unknown as { patternZ: Int32Array }).patternZ[0] = 99;
  assert.notEqual(z.validate(), true);
});

function timeCount(matcher: PatternMatcher, text: string): number {
  const start = performance.now();
  matcher.count(text);
  return performance.now() - start;
}

test("BUG: TwoWay stays linear on periodic patterns with many overlapping matches", () => {
  // After a full match in the short-period case the Crochemore-Perrin memory
  // must keep the m - p prefix already known to match; resetting it to zero
  // rescans the whole right half per match, which is O(n·m) on a^m in a^n.
  const pattern = "a".repeat(2000);
  const text = "a".repeat(200_000);
  const linear = timeCount(new KnuthMorrisPratt(pattern), text);
  const twoWay = timeCount(new TwoWay(pattern), text);
  assert.ok(
    twoWay < 10 * linear + 40,
    `TwoWay took ${twoWay.toFixed(1)}ms vs KMP ${linear.toFixed(1)}ms`,
  );
  assert.equal(new TwoWay("aaa").count("aaaaaa"), 4);
});

test("BUG: BoyerMoore applies Galil's rule so overlapping matches stay O(n + m)", () => {
  for (const pattern of ["a".repeat(2000), "ab".repeat(1000)]) {
    const text = pattern.slice(0, 2).repeat(100_000);
    const linear = timeCount(new KnuthMorrisPratt(pattern), text);
    const bm = timeCount(new BoyerMoore(pattern), text);
    assert.ok(
      bm < 10 * linear + 40,
      `BoyerMoore took ${bm.toFixed(1)}ms vs KMP ${linear.toFixed(1)}ms`,
    );
  }
});

test("BUG: ShiftOr validate detects a corrupted match bit", () => {
  const shift = new ShiftOr("ababaca");
  (shift as unknown as { matchBit: number }).matchBit = 1;
  assert.notEqual(shift.validate(), true);
});

test("BUG: matchers scan the text lazily with O(m) extra space, not an O(n) encoding", () => {
  // The documented extra space is O(1)/O(m)/O(σ) for every matcher except
  // ZMatcher; encoding the whole text up front allocated 4n bytes (plus an
  // array of n one-character strings) before the first comparison.
  const length = 1_000_000;
  const texts = [
    "needle" + "x".repeat(length),
    "needle" + "\u{1F600}x".repeat(length / 2),
  ];
  const lazyMatchers = MATCHERS.filter(({ name }) => name !== "ZMatcher");
  for (const text of texts) {
    for (const { name, create } of lazyMatchers) {
      const matcher = create("needle");
      const before = process.memoryUsage().arrayBuffers;
      const iterator = matcher.matches(text);
      assert.equal(iterator.next().value, 0, name);
      const grown = process.memoryUsage().arrayBuffers - before;
      assert.ok(grown < length / 4, `${name} allocated ${grown} bytes of buffers`);
      iterator.return?.();
    }
  }
});

test("BUG: indexOf stays O(n + m) on inputs where the native search is O(n·m)", () => {
  const half = "a".repeat(1500);
  const pattern = `${half}b${half}`;
  const text = "a".repeat(600_000);
  let start = performance.now();
  const linear = new KnuthMorrisPratt(pattern).first(text);
  const kmpTime = performance.now() - start;
  start = performance.now();
  const found = indexOf(text, pattern);
  const indexOfTime = performance.now() - start;
  assert.equal(found, linear);
  assert.equal(indexOf(text + pattern, pattern, 5), text.length);
  assert.ok(
    indexOfTime < 10 * kmpTime + 40,
    `indexOf took ${indexOfTime.toFixed(1)}ms vs KMP ${kmpTime.toFixed(1)}ms`,
  );
});
