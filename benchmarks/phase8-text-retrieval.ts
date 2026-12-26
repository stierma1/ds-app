import {
  TextRetrievalIndex,
  levenshtein,
} from "../src/applications/text-retrieval/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomInt(random: () => number, limit: number): number {
  return Math.floor(random() * limit);
}

function milliseconds(run: () => void): number {
  const start = performance.now();
  run();
  return performance.now() - start;
}

const documentCount = Number(process.argv[2] ?? 1_500);
const vocabularySize = Number(process.argv[3] ?? 4_000);
const documentLength = Number(process.argv[4] ?? 70);
const random = seeded(0x0a10);

const vocabulary: string[] = [];
for (let index = 0; index < vocabularySize; index++) {
  vocabulary.push(`term${index.toString(32)}${String.fromCharCode(97 + (index % 26))}`);
}

const documents: string[] = [];
for (let doc = 0; doc < documentCount; doc++) {
  const tokens: string[] = [];
  for (let token = 0; token < documentLength; token++) {
    tokens.push(vocabulary[randomInt(random, vocabularySize)] as string);
  }
  documents.push(tokens.join(" "));
}

console.log(
  `Text retrieval benchmark: ${documentCount} documents, ${vocabularySize} terms, ${documentLength} tokens/doc`,
);

let index!: TextRetrievalIndex;
const buildMs = milliseconds(() => {
  index = TextRetrievalIndex.build(documents);
});
const stats = index.stats();
console.log(
  `index build: ${buildMs.toFixed(1)} ms, ${stats.postingCount.toLocaleString("en-US")} postings, ${stats.termCount.toLocaleString("en-US")} terms, ${stats.bitsPerPosting.toFixed(1)} bits/posting, valid=${index.validate()}`,
);

const queryCount = 1_000;
const commonTerms = vocabulary.slice(0, 200);
let conjunctiveMs = 0;
let conjunctiveHits = 0;
conjunctiveMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const first = commonTerms[randomInt(random, commonTerms.length)] as string;
    const second = commonTerms[randomInt(random, commonTerms.length)] as string;
    conjunctiveHits += index.conjunctive(`${first} ${second}`).length;
  }
});
console.log(
  `conjunctive queries: ${queryCount.toLocaleString("en-US")} in ${conjunctiveMs.toFixed(1)} ms (hits=${conjunctiveHits.toLocaleString("en-US")})`,
);

let wandMs = 0;
let wandHits = 0;
wandMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const terms: string[] = [];
    for (let term = 0; term < 3; term++) {
      terms.push(commonTerms[randomInt(random, commonTerms.length)] as string);
    }
    wandHits += index.search(terms.join(" "), { topK: 10, algorithm: "wand" }).length;
  }
});
console.log(
  `WAND top-10 queries: ${queryCount.toLocaleString("en-US")} in ${wandMs.toFixed(1)} ms (results=${wandHits.toLocaleString("en-US")})`,
);

let maxScoreMs = 0;
maxScoreMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const terms: string[] = [];
    for (let term = 0; term < 3; term++) {
      terms.push(commonTerms[randomInt(random, commonTerms.length)] as string);
    }
    maxScoreMs += index.search(terms.join(" "), {
      topK: 10,
      algorithm: "maxscore",
    }).length;
  }
});
console.log(
  `MaxScore top-10 queries: ${queryCount.toLocaleString("en-US")} in ${maxScoreMs.toFixed(1)} ms`,
);

let phraseMs = 0;
let phraseHits = 0;
phraseMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const doc = documents[randomInt(random, documents.length)] as string;
    const tokens = doc.split(" ").filter((token) => token.length > 0);
    const start = randomInt(random, Math.max(1, tokens.length - 1));
    const phrase = `${tokens[start]} ${tokens[start + 1]}`;
    phraseHits += index.phrase(`"${phrase}"`).length;
  }
});
console.log(
  `phrase queries: ${queryCount.toLocaleString("en-US")} in ${phraseMs.toFixed(1)} ms (hits=${phraseHits.toLocaleString("en-US")})`,
);

let completionMs = 0;
let completionChecksum = 0;
completionMs = milliseconds(() => {
  for (let query = 0; query < queryCount; query++) {
    const term = vocabulary[randomInt(random, vocabulary.length)] as string;
    const prefix = term.slice(0, 3 + randomInt(random, 3));
    completionChecksum += index.complete(prefix, 5).length;
  }
});
console.log(
  `autocomplete: ${queryCount.toLocaleString("en-US")} queries in ${completionMs.toFixed(1)} ms (results=${completionChecksum.toLocaleString("en-US")})`,
);

const suggestCount = 300;
let suggestMs = 0;
let suggestHits = 0;
suggestMs = milliseconds(() => {
  for (let query = 0; query < suggestCount; query++) {
    const term = vocabulary[randomInt(random, vocabulary.length)] as string;
    const cut = randomInt(random, term.length);
    const typo = term.slice(0, cut) + term.slice(Math.min(term.length, cut + 1));
    suggestHits += index.suggest(typo, { maxDistance: 2, limit: 5 }).length;
  }
});
console.log(
  `spelling suggestions: ${suggestCount.toLocaleString("en-US")} queries in ${suggestMs.toFixed(1)} ms (results=${suggestHits.toLocaleString("en-US")})`,
);

let nearMs = 0;
let clusterCount = 0;
nearMs = milliseconds(() => {
  clusterCount = index.nearDuplicates({
    shingle: 5,
    bands: 20,
    threshold: 0.5,
  }).length;
});
console.log(
  `near-duplicate scan: ${documentCount.toLocaleString("en-US")} documents in ${nearMs.toFixed(1)} ms (clusters=${clusterCount})`,
);

let distance = 0;
const distanceMs = milliseconds(() => {
  for (let query = 0; query < 10_000; query++) {
    distance += levenshtein("suffix", "sufix");
  }
});
console.log(
  `Levenshtein baseline: 10,000 calls in ${distanceMs.toFixed(1)} ms (checksum=${distance})`,
);
