import {
  BoyerMoore,
  BoyerMooreHorspool,
  indexOf,
  KnuthMorrisPratt,
  RabinKarp,
  ShiftOr,
  Sunday,
  TwoWay,
  zArray,
  ZMatcher,
} from "../src/index.ts";
import type { MatcherOptions, PatternMatcher } from "../src/index.ts";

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

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function randomText(
  random: () => number,
  length: number,
  alphabet: string,
): string {
  let text = "";
  for (let index = 0; index < length; index++) {
    text += alphabet.charAt(randomInt(random, 0, alphabet.length - 1));
  }
  return text;
}

function runMatcher(
  name: string,
  matcher: PatternMatcher,
  text: string,
): Record<string, string> {
  let sink = 0;
  const searchMs = milliseconds(() => {
    sink += matcher.count(text);
  });
  const firstMs = milliseconds(() => {
    sink += matcher.first(text);
  });
  const validateMs = milliseconds(() => {
    if (matcher.validate() !== true) {
      throw new Error(`${name} failed validation`);
    }
  });
  return {
    matcher: name,
    pattern: String(matcher.pattern.length),
    "count ms": searchMs.toFixed(2),
    "first ms": firstMs.toFixed(2),
    "validate ms": validateMs.toFixed(2),
    matches: String(sink),
  };
}

function run(): void {
  const random = seeded(0x35_00_07);
  const text = randomText(random, 200_000, "abcdefghijklmnopqrstuvwxyz ");
  const shortPattern = text.slice(20_000, 20_012);
  const longPattern = text.slice(50_000, 50_400);
  console.log("\nPart 35 string-search matchers");
  console.log(`text length ${text.length}, patterns ${shortPattern.length} and ${longPattern.length}`);

  for (const pattern of [shortPattern, longPattern]) {
    const options: MatcherOptions = { overlapping: true };
    const rows = [
      runMatcher("KnuthMorrisPratt", new KnuthMorrisPratt(pattern, options), text),
      runMatcher("BoyerMoore", new BoyerMoore(pattern, options), text),
      runMatcher("BoyerMooreHorspool", new BoyerMooreHorspool(pattern, options), text),
      runMatcher("Sunday", new Sunday(pattern, options), text),
      runMatcher("RabinKarp", new RabinKarp(pattern, options), text),
      runMatcher("ZMatcher", new ZMatcher(pattern, options), text),
      runMatcher("ShiftOr", new ShiftOr(pattern, options), text),
      runMatcher("TwoWay", new TwoWay(pattern, options), text),
    ];
    console.table(rows);
  }

  {
    const pattern = "a".repeat(40) + "b";
    const adversarial = "a".repeat(200_000);
    const rows = [
      runMatcher("KnuthMorrisPratt", new KnuthMorrisPratt(pattern), adversarial),
      runMatcher("BoyerMoore", new BoyerMoore(pattern), adversarial),
      runMatcher("BoyerMooreHorspool", new BoyerMooreHorspool(pattern), adversarial),
      runMatcher("Sunday", new Sunday(pattern), adversarial),
      runMatcher("ShiftOr", new ShiftOr(pattern), adversarial),
      runMatcher("TwoWay", new TwoWay(pattern), adversarial),
    ];
    console.log("\nAdversarial periodic text (200k 'a', pattern 40 'a' + 'b')");
    console.table(rows);
  }

  {
    // Every position matches: Galil's rule (BoyerMoore) and the Two-Way memory
    // keep these linear, while Horspool, Sunday, and Rabin-Karp verification
    // are O(n·m) here as documented.
    const pattern = "a".repeat(1000);
    const adversarial = "a".repeat(200_000);
    const rows = [
      runMatcher("KnuthMorrisPratt", new KnuthMorrisPratt(pattern), adversarial),
      runMatcher("BoyerMoore", new BoyerMoore(pattern), adversarial),
      runMatcher("ZMatcher", new ZMatcher(pattern), adversarial),
      runMatcher("ShiftOr", new ShiftOr(pattern), adversarial),
      runMatcher("TwoWay", new TwoWay(pattern), adversarial),
      runMatcher("BoyerMooreHorspool", new BoyerMooreHorspool(pattern), adversarial),
    ];
    console.log("\nAll-overlapping matches (200k 'a', pattern 1000 'a')");
    console.table(rows);
  }

  {
    const patterns: string[] = [];
    while (patterns.length < 300) {
      patterns.push(randomText(random, 24, "abcdefghijklmnopqrstuvwxyz "));
    }
    let sink = 0;
    const multiMs = milliseconds(() => {
      const found = RabinKarp.multi(text, patterns);
      for (const positions of found.values()) {
        sink += positions.length;
      }
    });
    const separateMs = milliseconds(() => {
      for (const pattern of patterns) {
        sink += new RabinKarp(pattern).count(text);
      }
    });
    console.log("\nRabinKarp.multi: 300 patterns of length 24 over 200k characters");
    console.table([
      {
        "multi ms": multiMs.toFixed(2),
        "separate ms": separateMs.toFixed(2),
        matches: String(sink),
      },
    ]);
  }

  {
    const sample = text.slice(0, 80_000);
    const pattern = shortPattern.slice(0, 16);
    const tableMs = milliseconds(() => {
      zArray(sample);
    });
    const nativeMs = milliseconds(() => {
      indexOf(sample, pattern);
    });
    const periodicHalf = "a".repeat(1000);
    const periodicMs = milliseconds(() => {
      indexOf("a".repeat(200_000), `${periodicHalf}b${periodicHalf}`);
    });
    const approximate = new ShiftOr(pattern);
    const approximateMs = milliseconds(() => {
      approximate.approximate(text.slice(0, 20_000), 2);
    });
    console.log("\nUtilities");
    console.table([
      {
        operation: "zArray 80k",
        "ms": tableMs.toFixed(2),
      },
      {
        operation: "indexOf 80k",
        "ms": nativeMs.toFixed(2),
      },
      {
        operation: "indexOf 200k 'a', pattern a^1000 b a^1000",
        "ms": periodicMs.toFixed(2),
      },
      {
        operation: "ShiftOr.approximate 20k, k=2",
        "ms": approximateMs.toFixed(2),
      },
    ]);
  }
}

run();
