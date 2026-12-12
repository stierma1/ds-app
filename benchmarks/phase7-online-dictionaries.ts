import { LcpTree, StringBTree } from "../src/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x1_0000_0000;
  };
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const SYLLABLES = [
  "inter",
  "intra",
  "intern",
  "internet",
  "internal",
  "interval",
  "trie",
  "tree",
  "trans",
  "string",
  "storage",
  "struct",
  "prefix",
  "pre",
  "pro",
  "con",
];

function makeKey(random: () => number, index: number): string {
  let key = SYLLABLES[Math.floor(random() * SYLLABLES.length)] as string;
  for (let part = 0; part < 2; part++) {
    key += SYLLABLES[Math.floor(random() * SYLLABLES.length)];
  }
  return `${key}-${index.toString(36).padStart(6, "0")}`;
}

function run(): void {
  console.log("\nPart 38 online dictionaries");
  const random = seeded(0x38_00_38);

  const treeRows: Record<string, string>[] = [];
  for (const count of [1_000, 10_000, 50_000]) {
    const keys: string[] = [];
    for (let index = 0; index < count; index++) {
      keys.push(makeKey(random, index));
    }
    const dictionary = new LcpTree<number>();
    const buildMs = milliseconds(() => {
      for (let index = 0; index < keys.length; index++) {
        dictionary.set(keys[index] as string, index);
      }
    });
    dictionary.resetComparisonCounter();
    let sink = 0;
    const getMs = milliseconds(() => {
      for (let repeat = 0; repeat < 20_000; repeat++) {
        const key = keys[Math.floor(random() * keys.length)] as string;
        sink += dictionary.get(key) ?? 0;
      }
    });
    const comparisonsPerGet = dictionary.characterComparisons / 20_000;
    const prefixMs = milliseconds(() => {
      for (let repeat = 0; repeat < 2_000; repeat++) {
        for (const [, value] of dictionary.prefixRange("inter")) {
          sink += value;
        }
      }
    });
    const longestMs = milliseconds(() => {
      for (let repeat = 0; repeat < 20_000; repeat++) {
        const key = keys[Math.floor(random() * keys.length)] as string;
        sink += dictionary.longestPrefix(`${key}suffix`)?.[1] ?? 0;
      }
    });
    const lcpMs = milliseconds(() => {
      for (let repeat = 0; repeat < 20_000; repeat++) {
        const left = keys[Math.floor(random() * keys.length)] as string;
        const right = keys[Math.floor(random() * keys.length)] as string;
        sink += dictionary.lcp(left, right);
      }
    });
    const validateMs = milliseconds(() => {
      if (dictionary.validate() !== true) {
        throw new Error("LcpTree failed validation");
      }
    });
    treeRows.push({
      keys: String(count),
      height: String(dictionary.height),
      "build ms": buildMs.toFixed(2),
      "20k gets ms": getMs.toFixed(2),
      "cmp/get": comparisonsPerGet.toFixed(1),
      "2k prefixes ms": prefixMs.toFixed(2),
      "20k longest ms": longestMs.toFixed(2),
      "20k lcp ms": lcpMs.toFixed(2),
      "validate ms": validateMs.toFixed(2),
      sink: String(sink),
    });
  }
  console.table(treeRows);

  const btreeRows: Record<string, string>[] = [];
  const count = 20_000;
  const keys: string[] = [];
  for (let index = 0; index < count; index++) {
    keys.push(makeKey(random, index));
  }
  for (const blockSize of [8, 32, 128]) {
    const dictionary = new StringBTree<number>({ blockSize });
    const buildMs = milliseconds(() => {
      for (let index = 0; index < keys.length; index++) {
        dictionary.set(keys[index] as string, index);
      }
    });
    dictionary.resetCounters();
    dictionary.resetComparisonCounter();
    let sink = 0;
    const getMs = milliseconds(() => {
      for (let repeat = 0; repeat < 20_000; repeat++) {
        const key = keys[Math.floor(random() * keys.length)] as string;
        sink += dictionary.get(key) ?? 0;
      }
    });
    const readsPerGet = dictionary.reads / 20_000;
    const btreeComparisonsPerGet = dictionary.characterComparisons / 20_000;
    const prefixMs = milliseconds(() => {
      for (let repeat = 0; repeat < 2_000; repeat++) {
        for (const [, value] of dictionary.prefixRange("inter")) {
          sink += value;
        }
      }
    });
    const longestMs = milliseconds(() => {
      for (let repeat = 0; repeat < 5_000; repeat++) {
        const key = keys[Math.floor(random() * keys.length)] as string;
        sink += dictionary.longestPrefix(`${key}suffix`)?.[1] ?? 0;
      }
    });
    const validateMs = milliseconds(() => {
      if (dictionary.validate() !== true) {
        throw new Error("StringBTree failed validation");
      }
    });
    btreeRows.push({
      B: String(blockSize),
      keys: String(count),
      height: String(dictionary.height),
      "build ms": buildMs.toFixed(2),
      "20k gets ms": getMs.toFixed(2),
      "reads/get": readsPerGet.toFixed(1),
      "cmp/get": btreeComparisonsPerGet.toFixed(1),
      "transfers": String(dictionary.blockTransfers),
      "2k prefixes ms": prefixMs.toFixed(2),
      "5k longest ms": longestMs.toFixed(2),
      "validate ms": validateMs.toFixed(2),
      sink: String(sink),
    });
  }
  console.table(btreeRows);

  // Adversarial shared prefixes: n keys share a 1000-unit prefix and one key
  // ("b") shares nothing, so a query just above the shared block has an upper
  // search bound with LCP 0. A naive min(loLcp, hiLcp) skip pays L per level.
  const adversarialRows: Record<string, string>[] = [];
  const shared = "a".repeat(1_000);
  for (const n of [1_024, 4_096, 16_384]) {
    const dictionaries: Array<LcpTree<number> | StringBTree<number>> = [
      new LcpTree<number>(),
      new StringBTree<number>({ blockSize: 32 }),
    ];
    for (const dictionary of dictionaries) {
      for (let index = 0; index < n - 1; index++) {
        dictionary.set(shared + String(index).padStart(6, "0"), index);
      }
      dictionary.set("b", -1);
      dictionary.resetComparisonCounter();
      for (const query of [shared + "~", "a".repeat(999) + "~"]) {
        dictionary.get(query);
      }
      adversarialRows.push({
        structure: dictionary instanceof LcpTree ? "LcpTree" : "StringBTree",
        keys: String(n),
        L: "1001",
        "cmp/get": (dictionary.characterComparisons / 2).toFixed(1),
      });
    }
  }
  console.table(adversarialRows);
}

run();
