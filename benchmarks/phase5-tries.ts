import {
  AhoCorasick,
  CompressedTrie,
  DoubleArrayTrie,
  PatriciaTrie,
  StandardTrie,
  TernarySearchTrie,
} from "../src/index.ts";
import type { Trie } from "../src/tries/index.ts";

interface TrieFactory {
  name: string;
  create(): Trie<number>;
}

const tries: TrieFactory[] = [
  { name: "StandardTrie", create: () => new StandardTrie<number>() },
  { name: "CompressedTrie", create: () => new CompressedTrie<number>() },
  { name: "PatriciaTrie", create: () => new PatriciaTrie<number>() },
  { name: "TernarySearchTrie", create: () => new TernarySearchTrie<number>() },
  { name: "DoubleArrayTrie", create: () => new DoubleArrayTrie<number>() },
];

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

function randomWord(random: () => number, minimum: number, maximum: number): string {
  const alphabet = "abcdefghijklmnopqrstuvwxyz";
  const length = minimum + Math.floor(random() * (maximum - minimum + 1));
  let word = "";
  for (let index = 0; index < length; index++) {
    word += alphabet[Math.floor(random() * alphabet.length)] as string;
  }
  return word;
}

const count = 20_000;
const random = seeded(0x715e);
const keys = new Set<string>();
while (keys.size < count) {
  keys.add(randomWord(random, 3, 14));
}
const keyList = [...keys];
const misses = Array.from({ length: count }, () => `${randomWord(random, 3, 14)}zzz`);

console.log(`String tries, n = ${count}, key length 3-14`);
const rows: Array<Record<string, string | number>> = [];
for (const factory of tries) {
  const trie = factory.create();
  const before = process.memoryUsage().heapUsed;
  const insertMs = milliseconds(() => {
    for (let index = 0; index < keyList.length; index++) {
      trie.set(keyList[index] as string, index);
    }
  });
  const after = process.memoryUsage().heapUsed;
  if (trie.validate() !== true) {
    throw new Error(`${factory.name} failed validation after insert`);
  }

  let hits = 0;
  const hitMs = milliseconds(() => {
    for (const key of keyList) {
      if (trie.get(key) !== undefined) {
        hits++;
      }
    }
  });
  let missesHit = 0;
  const missMs = milliseconds(() => {
    for (const key of misses) {
      if (trie.get(key) !== undefined) {
        missesHit++;
      }
    }
  });

  let prefixed = 0;
  const prefixMs = milliseconds(() => {
    for (const key of keyList.slice(0, 1_000)) {
      for (const _ of trie.keys(key.slice(0, 2))) {
        prefixed++;
      }
    }
  });

  let longest = 0;
  const longestMs = milliseconds(() => {
    for (const key of keyList) {
      if (trie.longestPrefix(`${key}suffix`) !== undefined) {
        longest++;
      }
    }
  });

  const deleteMs = milliseconds(() => {
    for (let index = 0; index < keyList.length; index += 2) {
      trie.delete(keyList[index] as string);
    }
  });
  if (trie.validate() !== true) {
    throw new Error(`${factory.name} failed validation after delete`);
  }

  rows.push({
    implementation: factory.name,
    "insert 20k ms": insertMs.toFixed(1),
    "hit lookup ms": hitMs.toFixed(1),
    "miss lookup ms": missMs.toFixed(1),
    "2k prefixes ms": prefixMs.toFixed(1),
    "longestPrefix ms": longestMs.toFixed(1),
    "delete half ms": deleteMs.toFixed(1),
    "heap delta MB": ((after - before) / 1024 / 1024).toFixed(1),
    hits,
    missesHit,
    prefixed,
    longest,
  });
}
console.table(rows);

const patterns: string[] = [];
for (let index = 0; index < 2_000; index++) {
  patterns.push(randomWord(random, 4, 9));
}
let text = "";
for (let index = 0; index < 30_000; index++) {
  text += randomWord(random, 1, 3);
}

const automaton = new AhoCorasick<number>();
for (let index = 0; index < patterns.length; index++) {
  automaton.add(patterns[index] as string, index);
}
const buildMs = milliseconds(() => automaton.build());
let matches = 0;
const searchMs = milliseconds(() => {
  matches = automaton.search(text).length;
});
if (automaton.validate() !== true) {
  throw new Error("AhoCorasick failed validation");
}

let bruteMatches = 0;
const bruteMs = milliseconds(() => {
  for (let start = 0; start <= text.length; start++) {
    for (const pattern of patterns) {
      if (text.startsWith(pattern, start)) {
        bruteMatches++;
      }
    }
  }
});
if (matches !== bruteMatches) {
  throw new Error(`AhoCorasick reported ${matches}, brute force ${bruteMatches}`);
}

console.log(
  `Aho-Corasick, ${patterns.length} patterns, ${text.length} text characters`,
);
console.table([
  {
    implementation: "AhoCorasick",
    "build ms": buildMs.toFixed(1),
    "search ms": searchMs.toFixed(1),
    matches,
  },
  {
    implementation: "brute force",
    "build ms": "0.0",
    "search ms": bruteMs.toFixed(1),
    matches: bruteMatches,
  },
]);
