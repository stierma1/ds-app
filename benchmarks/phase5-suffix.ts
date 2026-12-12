import {
  FMIndex,
  LCPArray,
  SuffixArray,
  SuffixTree,
} from "../src/index.ts";
import type { SuffixIndex } from "../src/suffix/index.ts";

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

const ALPHABET = "abcdefghijklmnopqrstuvwxyz ";
const random = seeded(0x5a17);

function randomText(length: number): string {
  let text = "";
  for (let index = 0; index < length; index++) {
    text += ALPHABET[Math.floor(random() * ALPHABET.length)] as string;
  }
  return text;
}

function randomPattern(text: string, minimum = 4, maximum = 10): string {
  const length = Math.min(
    text.length,
    minimum + Math.floor(random() * (maximum - minimum + 1)),
  );
  const start = Math.floor(random() * (text.length - length + 1));
  return text.slice(start, start + length);
}

function bruteCount(text: string, patterns: readonly string[]): number {
  let count = 0;
  for (const pattern of patterns) {
    for (let start = 0; start + pattern.length <= text.length; start++) {
      if (text.startsWith(pattern, start)) {
        count++;
      }
    }
  }
  return count;
}

function bytesSince(before: number): string {
  return ((process.memoryUsage().heapUsed - before) / 1024 / 1024).toFixed(1);
}

const sizes = [2_000, 10_000, 50_000];
const rows: Array<Record<string, string | number>> = [];

for (const size of sizes) {
  const text = randomText(size);
  const patterns = Array.from({ length: 400 }, () => randomPattern(text));
  const misses = Array.from({ length: 400 }, () => randomPattern(text, 6, 12));

  const implementations: Array<{
    name: string;
    create: () => SuffixIndex;
  }> = [
    {
      name: "SuffixArray (SA-IS)",
      create: () => new SuffixArray(text),
    },
    {
      name: "SuffixArray (doubling)",
      create: () => new SuffixArray(text, { algorithm: "doubling" }),
    },
    { name: "SuffixTree", create: () => new SuffixTree(text) },
    { name: "LCPArray", create: () => new LCPArray(text) },
    { name: "FM-index", create: () => new FMIndex(text) },
  ];

  for (const implementation of implementations) {
    const before = process.memoryUsage().heapUsed;
    let index!: SuffixIndex;
    const buildMs = milliseconds(() => {
      index = implementation.create();
    });
    const heap = bytesSince(before);
    if (index.validate() !== true) {
      throw new Error(`${implementation.name} failed validation`);
    }

    let totalHits = 0;
    const searchMs = milliseconds(() => {
      for (const pattern of patterns) {
        totalHits += index.search(pattern).length;
      }
    });

    let totalCount = 0;
    const countMs = milliseconds(() => {
      for (const pattern of patterns) {
        totalCount += index.count(pattern);
      }
    });
    if (totalCount !== totalHits) {
      throw new Error(`${implementation.name} count/search disagree`);
    }

    let falseHits = 0;
    const missMs = milliseconds(() => {
      for (const pattern of misses) {
        if (index.contains(pattern)) {
          falseHits++;
        }
      }
    });

    let repeatLength = 0;
    const repeatMs = milliseconds(() => {
      repeatLength = index.longestRepeatedSubstring().length;
    });

    let lastLength = 0;
    const bwtMs = milliseconds(() => {
      lastLength = index.bwt().last.length;
    });
    if (lastLength !== size + 1) {
      throw new Error(`${implementation.name} BWT length mismatch`);
    }

    let lcpTotal = 0;
    const lcpMs = milliseconds(() => {
      const suffixArray = index.suffixArray();
      for (let step = 0; step < 2_000 && suffixArray.length > 1; step++) {
        const left = suffixArray[step % suffixArray.length] as number;
        const right = suffixArray[(step * 7 + 1) % suffixArray.length] as number;
        lcpTotal += index.lcp(left, right);
      }
    });

    rows.push({
      size,
      implementation: implementation.name,
      "build ms": buildMs.toFixed(1),
      "heap MB": heap,
      "400 searches ms": searchMs.toFixed(1),
      "400 counts ms": countMs.toFixed(1),
      "400 misses ms": missMs.toFixed(1),
      "2000 LCPs ms": lcpMs.toFixed(1),
      "repeat ms": repeatMs.toFixed(1),
      "bwt ms": bwtMs.toFixed(1),
      hits: totalHits,
      falseHits,
      "repeat length": repeatLength,
      lcpTotal,
    });
  }

  const bruteSample = patterns.slice(0, 120);
  let bruteTotal = 0;
  const bruteMs = milliseconds(() => {
    bruteTotal = bruteCount(text, bruteSample);
  });
  const indexed = new SuffixArray(text);
  let indexedTotal = 0;
  const indexedMs = milliseconds(() => {
    for (const pattern of bruteSample) {
      indexedTotal += indexed.count(pattern);
    }
  });
  if (bruteTotal !== indexedTotal) {
    throw new Error("SA-IS search disagrees with brute force");
  }
  rows.push({
    size,
    implementation: "brute force (120 patterns)",
    "build ms": 0,
    "heap MB": 0,
    "400 searches ms": 0,
    "400 counts ms": bruteMs.toFixed(1),
    "400 misses ms": 0,
    "2000 LCPs ms": 0,
    "repeat ms": 0,
    "bwt ms": 0,
    hits: bruteTotal,
    falseHits: 0,
    "repeat length": 0,
    lcpTotal: 0,
  });
  rows.push({
    size,
    implementation: "SA-IS (120 patterns)",
    "build ms": 0,
    "heap MB": 0,
    "400 searches ms": 0,
    "400 counts ms": indexedMs.toFixed(1),
    "400 misses ms": 0,
    "2000 LCPs ms": 0,
    "repeat ms": 0,
    "bwt ms": 0,
    hits: indexedTotal,
    falseHits: 0,
    "repeat length": 0,
    lcpTotal: 0,
  });
}

console.log(
  "Suffix indexes: SA-IS, prefix doubling, Ukkonen tree, Kasai LCP, FM-index; 400 patterns per size",
);
console.table(rows);

const adversarial = [
  "a".repeat(20_000),
  "ab".repeat(10_000),
  "abc".repeat(6_666),
];
for (const text of adversarial) {
  const rows: Array<Record<string, string | number>> = [];
  for (const implementation of [
    { name: "SA-IS", create: () => new SuffixArray(text) },
    {
      name: "doubling",
      create: () => new SuffixArray(text, { algorithm: "doubling" }),
    },
    { name: "tree", create: () => new SuffixTree(text) },
    { name: "FM-index", create: () => new FMIndex(text) },
  ]) {
    const before = process.memoryUsage().heapUsed;
    let index!: SuffixIndex;
    const buildMs = milliseconds(() => {
      index = implementation.create();
    });
    if (index.validate() !== true) {
      throw new Error(`${implementation.name} failed adversarial validation`);
    }
    const searchMs = milliseconds(() => {
      for (let step = 0; step < 200; step++) {
        index.search(text.slice(step, step + 12));
      }
    });
    rows.push({
      implementation: implementation.name,
      "build ms": buildMs.toFixed(1),
      "heap MB": bytesSince(before),
      "200 searches ms": searchMs.toFixed(1),
      "repeat length": index.longestRepeatedSubstring().length,
    });
  }
  console.log(`Adversarial text, length ${text.length}, period ${text.slice(0, 3)}`);
  console.table(rows);
}
