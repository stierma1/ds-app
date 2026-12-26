import test from "node:test";
import assert from "node:assert/strict";
import {
  BM25,
  CompletionTrie,
  ConcurrentModificationError,
  Index,
  InvertedIndex,
  MinHashLSH,
  PostingList,
  SearchIndex,
  TextRetrievalIndex,
  TextRetrievalSolver,
  UnsupportedError,
  bm25Idf,
  bm25Score,
  bm25TermScore,
  buildIndex,
  editDistance,
  encodeWordVector,
  foldTerm,
  jaccardSimilarity,
  levenshtein,
  minhashSignature,
  minhashSimilarity,
  shingles,
  tokenize,
  vectorLevenshtein,
} from "../../src/index.ts";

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

function makeDocuments(count: number, vocabularySize: number, seed: number): string[] {
  const random = seeded(seed);
  const vocabulary = Array.from(
    { length: vocabularySize },
    (_, index) => `word${index.toString(36)}`,
  );
  const documents: string[] = [];
  for (let doc = 0; doc < count; doc++) {
    const length = randomInt(random, 16);
    const tokens: string[] = [];
    for (let token = 0; token < length; token++) {
      tokens.push(vocabulary[randomInt(random, vocabularySize)] as string);
    }
    documents.push(tokens.join(" "));
  }
  return documents;
}

function referenceScores(
  documents: readonly string[],
  query: string,
  topK: number,
  options: {
    mode?: "or" | "and";
    k1?: number;
    b?: number;
    minScore?: number;
  } = {},
): Array<{ doc: number; score: number }> {
  const k1 = options.k1 ?? 1.2;
  const b = options.b ?? 0.75;
  const mode = options.mode ?? "or";
  const minScore = options.minScore ?? -Infinity;
  const docTokens = documents.map((text) => tokenize(text));
  const docLengths = docTokens.map((tokens) => tokens.length);
  const averageLength = documents.length === 0
    ? 0
    : docLengths.reduce((sum, length) => sum + length, 0) / documents.length;
  const queryTokens = tokenize(query);
  const weights = new Map<string, number>();
  for (const token of queryTokens) {
    weights.set(token, (weights.get(token) ?? 0) + 1);
  }
  const terms = [...weights.keys()];
  if (terms.length === 0) {
    return [];
  }
  const documentFrequency = new Map<string, number>();
  for (const term of terms) {
    let df = 0;
    for (const tokens of docTokens) {
      if (tokens.includes(term)) {
        df++;
      }
    }
    documentFrequency.set(term, df);
  }
  const results: Array<{ doc: number; score: number }> = [];
  for (let doc = 0; doc < documents.length; doc++) {
    const tokens = docTokens[doc] as string[];
    let score = 0;
    let matchedTerms = 0;
    for (const term of terms) {
      let tf = 0;
      for (const token of tokens) {
        if (token === term) {
          tf++;
        }
      }
      if (tf > 0) {
        matchedTerms++;
      }
      const df = documentFrequency.get(term) as number;
      const idf = documents.length === 0
        ? 0
        : Math.log(1 + (documents.length - df + 0.5) / (df + 0.5));
      const normalized = averageLength > 0
        ? (docLengths[doc] as number) / averageLength
        : 0;
      const denominator = tf + k1 * (1 - b + b * normalized);
      const contribution = tf === 0 || denominator <= 0
        ? 0
        : idf * (tf * (k1 + 1)) / denominator;
      score += contribution * (weights.get(term) as number);
    }
    if (mode === "and" && matchedTerms !== terms.length) {
      continue;
    }
    if (score >= minScore && score > 0) {
      results.push({ doc, score });
    }
  }
  results.sort((left, right) => right.score - left.score || left.doc - right.doc);
  return Number.isFinite(topK) ? results.slice(0, topK) : results;
}

function referencePhrase(documents: readonly string[], phrase: string): number[] {
  const phraseTokens = tokenize(phrase);
  if (phraseTokens.length === 0) {
    return [];
  }
  const matches: number[] = [];
  for (let doc = 0; doc < documents.length; doc++) {
    const tokens = tokenize(documents[doc] as string);
    let found = false;
    for (
      let start = 0;
      start + phraseTokens.length <= tokens.length;
      start++
    ) {
      let equal = true;
      for (let offset = 0; offset < phraseTokens.length; offset++) {
        if (tokens[start + offset] !== phraseTokens[offset]) {
          equal = false;
          break;
        }
      }
      if (equal) {
        found = true;
        break;
      }
    }
    if (found) {
      matches.push(doc);
    }
  }
  return matches;
}

test("A10 example: search, phrase, complete, suggest, and near duplicates", () => {
  const documents = [
    {
      id: "suffix-notes",
      text: "suffix arrays are data structures for text retrieval and suffix search",
    },
    {
      id: "array-construction",
      text: "suffix array construction sorts suffixes; data structures support queries",
    },
    {
      id: "array-overview",
      text: "a suffix array stores every suffix of a text",
    },
    {
      id: "cooking",
      text: "a collection of cooking recipes with tomatoes and basil",
    },
    {
      id: "duplicate",
      text: "a suffix array stores every suffix of a text",
    },
  ];
  const index = Index.build(documents, { positions: true });
  assert.equal(index.validate(), true);
  assert.equal(index.documentCount, 5);
  assert.ok(index.vocabularySize > 0);
  assert.ok(index.postingCount > 0);
  assert.ok(index.bitsPerPosting() > 0);

  const results = index.search("data structures", { topK: 10 });
  assert.equal(results.length, 2);
  assert.deepEqual(results.map((entry) => entry.doc), [
    "array-construction",
    "suffix-notes",
  ]);
  assert.ok((results[0]?.score ?? 0) > (results[1]?.score ?? 0));

  assert.deepEqual(index.phrase('"suffix array"'), [
    "array-construction",
    "array-overview",
    "duplicate",
  ]);
  assert.deepEqual(index.phrase("suffix array"), [
    "array-construction",
    "array-overview",
    "duplicate",
  ]);
  assert.deepEqual(index.conjunctive("suffix array"), [
    "array-construction",
    "array-overview",
    "duplicate",
  ]);

  const completions = index.complete("suff", 5);
  assert.ok(completions.length > 0);
  assert.ok(completions.every((term) => term.startsWith("suff")));
  assert.equal(completions[0], "suffix");

  const suggestions = index.suggest("sufix");
  assert.ok(suggestions.includes("suffix"));
  assert.equal(suggestions[0], "suffix");

  const clusters = index.nearDuplicates({ shingle: 3, bands: 10, threshold: 0.5 });
  assert.deepEqual(clusters, [["array-overview", "duplicate"]]);
  const pairs = index.nearDuplicatePairs({ shingle: 3, bands: 10, threshold: 0.5 });
  assert.equal(pairs.length, 1);
  assert.equal(pairs[0]?.a, "array-overview");
  assert.equal(pairs[0]?.b, "duplicate");
  assert.ok((pairs[0]?.estimatedSimilarity ?? 0) > 0.7);
  assert.equal(pairs[0]?.jaccard, 1);
  assert.equal(index.validate(), true);

  assert.equal(Index, TextRetrievalIndex);
  assert.equal(Index, InvertedIndex);
  assert.equal(Index, SearchIndex);
  assert.equal(Index, TextRetrievalSolver);
  assert.equal(buildIndex(documents).documentCount, 5);
});

test("tokenization applies case folding, stop words, length filters, and custom tokenizers", () => {
  assert.deepEqual(tokenize("The QUICK, brown fox! 42"), [
    "the",
    "quick",
    "brown",
    "fox",
    "42",
  ]);
  assert.deepEqual(tokenize("The quick fox", { caseSensitive: true }), [
    "The",
    "quick",
    "fox",
  ]);
  assert.deepEqual(tokenize("The quick fox", { stopWords: ["the"] }), [
    "quick",
    "fox",
  ]);
  assert.deepEqual(
    tokenize("a bb ccc dddd", { minTokenLength: 2, maxTokenLength: 3 }),
    ["bb", "ccc"],
  );
  assert.deepEqual(
    tokenize("don't stop co-operating", {}),
    ["don't", "stop", "co", "operating"],
  );
  assert.deepEqual(tokenize("CAFÉ Naïve"), ["café", "naïve"]);
  assert.deepEqual(
    tokenize("a,b,c", { tokenizer: (text) => text.split(",") }),
    ["a", "b", "c"],
  );
  assert.deepEqual(tokenize("İstanbul"), ["İstanbul"]);
  assert.throws(() => tokenize(42 as unknown as string), TypeError);
  assert.throws(() => tokenize("x", { stopWords: "the" as unknown as string[] }), TypeError);
  assert.throws(() => tokenize("x", { minTokenLength: 0 }), RangeError);
  assert.throws(
    () => tokenize("x", { minTokenLength: 3, maxTokenLength: 2 }),
    RangeError,
  );
  assert.throws(
    () => tokenize("x", { tokenizer: () => [1 as unknown as string] }),
    TypeError,
  );
});

test("PostingList encodes blocks, supports nextGEQ, and stays valid under updates", () => {
  const entries = [1, 2, 5, 9, 20, 21, 100, 4000].map((doc, index) => ({
    doc,
    frequency: (index % 3) + 1,
    positions: Array.from(
      { length: (index % 3) + 1 },
      (_, pos) => index * 10 + pos * 2,
    ),
  }));
  const list = PostingList.fromEntries(entries, { blockSize: 3 });
  assert.equal(list.length, 8);
  assert.equal(list.blockCount, 3);
  assert.equal(list.positional, true);
  assert.equal(list.validate(), true);
  assert.ok(list.bitSize > 0);
  assert.equal(list.select(0), 1);
  assert.equal(list.select(7), 4000);
  assert.equal(list.select(8), undefined);
  assert.throws(() => list.select(-1), RangeError);
  assert.equal(list.docAt(4), 20);
  assert.equal(list.frequencyAt(0), 1);
  assert.deepEqual(list.positionsAt(0), [0]);
  assert.equal(list.get(-1), undefined);
  assert.equal(list.get(8), undefined);

  for (const target of [-5, 0, 1, 2, 3, 5, 6, 9, 10, 20, 21, 22, 100, 3999, 4000, 5000]) {
    const expectedIndex = entries.findIndex((entry) => entry.doc >= target);
    assert.equal(list.lowerBound(target), expectedIndex === -1 ? entries.length : expectedIndex);
    assert.equal(list.nextGEQ(target), expectedIndex === -1 ? undefined : entries[expectedIndex]?.doc);
    assert.deepEqual(
      list.nextPostingGEQ(target),
      expectedIndex === -1 ? undefined : entries[expectedIndex],
    );
  }

  const added = list.withEntry({ doc: 5000, frequency: 2, positions: [1, 9] });
  assert.equal(added.length, 9);
  assert.equal(added.nextGEQ(4001), 5000);
  assert.equal(list.nextGEQ(4001), undefined);
  const removed = added.withoutDoc(20);
  assert.equal(removed.length, 8);
  assert.equal(removed.nextGEQ(20), 21);
  assert.equal(removed.validate(), true);
  assert.equal(list.withoutDoc(999), list);

  const unpositioned = PostingList.fromEntries(
    [{ doc: 0, frequency: 3 }, { doc: 10, frequency: 1 }],
    { blockSize: 1 },
  );
  assert.equal(unpositioned.positional, false);
  assert.deepEqual(unpositioned.positionsAt(0), []);
  assert.deepEqual(unpositioned.toArray(), [
    { doc: 0, frequency: 3 },
    { doc: 10, frequency: 1 },
  ]);
  assert.equal(unpositioned.validate(), true);

  const reversed = PostingList.fromEntries([...entries].reverse());
  assert.equal(reversed.validate(), true);
  assert.deepEqual(reversed.toArray(), entries);

  assert.throws(
    () => PostingList.fromEntries([{ doc: 1, frequency: 1 }, { doc: 1, frequency: 2 }]),
    RangeError,
  );
  assert.throws(
    () => PostingList.fromEntries([{ doc: 1, frequency: 2, positions: [0] }]),
    RangeError,
  );
  assert.throws(
    () => PostingList.fromEntries([{ doc: 1, frequency: 1 }, { doc: 2, frequency: 1, positions: [0] }]),
    TypeError,
  );
});

test("BM25 helpers match the documented formula and validate arguments", () => {
  assert.equal(bm25Idf(0, 0), 0);
  assert.ok(Math.abs(bm25Idf(2, 5) - Math.log(1 + 3.5 / 2.5)) < 1e-12);
  assert.ok(bm25Idf(5, 5) > 0);
  assert.equal(bm25TermScore(0, 10, 5, 2), 0);
  const expected = 2 * 3 * 2.2 / (3 + 1.2 * (1 - 0.75 + 0.75 * 2));
  assert.ok(Math.abs(bm25TermScore(3, 10, 5, 2, 1.2, 0.75) - expected) < 1e-12);
  assert.ok(
    Math.abs(bm25Score(3, 10, 5, 2, 5) - bm25TermScore(3, 10, 5, bm25Idf(2, 5))) < 1e-12,
  );
  const bm25 = new BM25({ k1: 0.9, b: 0.4 });
  assert.equal(bm25.k1, 0.9);
  assert.equal(bm25.b, 0.4);
  assert.equal(bm25.idf(1, 3), bm25Idf(1, 3));
  assert.equal(bm25.score(2, 8, 6, 1, 3), bm25Score(2, 8, 6, 1, 3, 0.9, 0.4));
  assert.throws(() => bm25Idf(4, 3), RangeError);
  assert.throws(() => bm25Idf(-1, 3), RangeError);
  assert.throws(() => new BM25({ b: 1.5 }), RangeError);
  assert.throws(() => new BM25({ k1: -1 }), RangeError);
  assert.throws(() => bm25TermScore(-1, 1, 1, 1), RangeError);
});

test("ranked, conjunctive, and phrase search match a brute-force reference", () => {
  const documents = makeDocuments(35, 25, 0xa10);
  const index = TextRetrievalIndex.build(documents);
  assert.equal(index.validate(), true);
  const random = seeded(0x51a7);
  for (let queryIndex = 0; queryIndex < 30; queryIndex++) {
    const terms: string[] = [];
    const termCount = 1 + randomInt(random, 3);
    for (let term = 0; term < termCount; term++) {
      terms.push(`word${randomInt(random, 25).toString(36)}`);
    }
    const query = terms.join(" ");
    for (const topK of [1, 3, 5, 100, Infinity]) {
      const reference = referenceScores(documents, query, topK);
      for (const algorithm of ["wand", "maxscore", "exhaustive"] as const) {
        const actual = index.search(query, { topK, algorithm });
        assert.equal(actual.length, reference.length, `${query} ${algorithm} ${topK}`);
        for (let position = 0; position < reference.length; position++) {
          assert.equal(actual[position]?.doc, reference[position]?.doc);
          assert.ok(
            Math.abs((actual[position]?.score ?? 0) - (reference[position]?.score ?? 0)) < 1e-10,
          );
        }
      }
    }
    const andReference = referenceScores(documents, query, 100, { mode: "and" });
    const andActual = index.search(query, { mode: "and", topK: 100 });
    assert.deepEqual(
      andActual.map((entry) => entry.doc),
      andReference.map((entry) => entry.doc),
    );
    for (let position = 0; position < andReference.length; position++) {
      assert.ok(
        Math.abs((andActual[position]?.score ?? 0) - (andReference[position]?.score ?? 0)) < 1e-10,
      );
    }
    const conjunctiveReference = documents
      .map((text, doc) => ({ doc, tokens: tokenize(text) }))
      .filter(({ tokens }) => terms.every((term) => tokens.includes(term)))
      .map(({ doc }) => doc);
    assert.deepEqual(index.conjunctive(query), conjunctiveReference);
    const constrained = index.search(query, { topK: 100, minScore: 1.2 });
    const scoreReference = referenceScores(documents, query, 100, { minScore: 1.2 });
    assert.deepEqual(
      constrained.map((entry) => entry.doc),
      scoreReference.map((entry) => entry.doc),
    );
  }

  const phraseDocuments = [
    "a b c d",
    "b c a d",
    "a b b c c",
    "c b a",
    "a b c a b c",
  ];
  const phraseIndex = TextRetrievalIndex.build(phraseDocuments);
  for (const phrase of ["a b", "b c", "a b c", "b b c", "c a", "a a"]) {
    assert.deepEqual(
      phraseIndex.phrase(`"${phrase}"`),
      referencePhrase(phraseDocuments, phrase),
      phrase,
    );
  }
  assert.deepEqual(phraseIndex.phrase("a b", { topK: 1 }), [0]);
  assert.deepEqual(phraseIndex.phrase('"absent"'), []);
});

test("search handles ties by document order, repeated terms, and edge cases", () => {
  const index = TextRetrievalIndex.build(["alpha", "alpha", "beta"]);
  const results = index.search("alpha", { topK: 10, algorithm: "wand" });
  assert.deepEqual(results.map((entry) => entry.doc), [0, 1]);
  assert.equal(results[0]?.score, results[1]?.score);
  const repeated = index.search("alpha alpha", { topK: 10 });
  assert.deepEqual(repeated.map((entry) => entry.doc), [0, 1]);
  assert.ok(Math.abs((repeated[0]?.score ?? 0) - 2 * (results[0]?.score ?? 0)) < 1e-12);
  assert.deepEqual(index.search("missing", { topK: 5 }), []);
  assert.deepEqual(index.search("", { topK: 5 }), []);
  assert.deepEqual(index.search("alpha", { topK: 0 }), []);
  assert.deepEqual(index.search("alpha", { topK: Infinity }).length, 2);
  assert.throws(() => index.search(42 as unknown as string), TypeError);
  assert.throws(() => index.search("alpha", { topK: -1 }), RangeError);
  assert.throws(() => index.search("alpha", { mode: "xor" as unknown as "or" }), TypeError);
  assert.throws(
    () => index.search("alpha", { algorithm: "bad" as unknown as "wand" }),
    TypeError,
  );
  assert.throws(() => index.search("alpha", { minScore: Number.NaN }), TypeError);

  const empty = new TextRetrievalIndex();
  assert.equal(empty.search("anything").length, 0);
  assert.equal(empty.validate(), true);
  assert.equal(empty.averageDocumentLength, 0);
  assert.equal(empty.bitsPerPosting(), 0);
  assert.equal(empty.conjunctive("anything").length, 0);
  assert.equal(empty.phrase("anything").length, 0);
  assert.deepEqual(empty.complete("a", 5), []);
  assert.deepEqual(empty.suggest("a"), []);
  assert.deepEqual(empty.nearDuplicates(), []);
});

test("autocomplete ranks by collection frequency with branch-and-bound exactness", () => {
  const documents = [
    "car cart cart cart cargo",
    "carbon carbon carbon carbon carbon",
    "cat cats catalog",
    "dog dog dog",
    "ca",
  ];
  const index = TextRetrievalIndex.build(documents);
  assert.deepEqual(index.complete("car", 10), ["carbon", "cart", "car", "cargo"]);
  assert.deepEqual(index.complete("car", 2), ["carbon", "cart"]);
  assert.deepEqual(index.complete("CAR", 1), ["carbon"]);
  assert.deepEqual(index.complete("", 3), ["carbon", "cart", "dog"]);
  assert.deepEqual(index.complete("zzz", 3), []);
  assert.deepEqual(index.complete("car", 0), []);
  const stats = index.completeWithStats("car", 2);
  assert.equal(stats[0]?.term, "carbon");
  assert.equal(stats[0]?.popularity, 5);
  assert.equal(stats[0]?.df, 1);
  assert.equal(index.validate(), true);

  const trie = new CompletionTrie();
  trie.insert("a", 1, 1);
  trie.insert("ab", 5, 2);
  trie.insert("ac", 5, 1);
  trie.insert("b", 3, 1);
  assert.equal(trie.validate(), true);
  assert.deepEqual(
    trie.complete("a", 10).map((entry) => entry.term),
    ["ab", "ac", "a"],
  );
  assert.throws(() => trie.insert("a", 1, 1), RangeError);
  assert.throws(() => index.complete(4 as unknown as string), TypeError);
  assert.throws(() => index.complete("a", -1), RangeError);
});

test("spelling correction matches brute-force Levenshtein through both methods", () => {
  assert.equal(levenshtein("kitten", "sitting"), 3);
  assert.equal(levenshtein("flaw", "lawn"), 2);
  assert.equal(levenshtein("", "abc"), 3);
  assert.equal(levenshtein("abc", "abc"), 0);
  assert.equal(editDistance, levenshtein);
  const vectorA = encodeWordVector("kitten", 10);
  const vectorB = encodeWordVector("sitting", 10);
  assert.equal(vectorLevenshtein(vectorA, vectorB), 3);
  assert.throws(() => encodeWordVector("abcdef", 4), RangeError);

  const vocabulary = [
    "suffix",
    "suffixes",
    "array",
    "arrays",
    "search",
    "research",
    "trie",
    "tree",
    "text",
    "next",
    "data",
    "date",
    "café",
    "cafe",
  ];
  const documents = vocabulary.map((term, index) => `${term} ${term} ${index % 3 === 0 ? term : ""}`);
  const index = TextRetrievalIndex.build(documents);
  const queries = ["sufix", "sufixes", "aray", "serch", "tre", "dat", "cafe", "zzzz", ""];
  for (const query of queries) {
    for (const maxDistance of [0, 1, 2, 3]) {
      for (const limit of [1, 3, 10]) {
        const brute = vocabulary
          .map((term) => ({ term, distance: levenshtein(query, term) }))
          .filter((entry) => entry.distance <= maxDistance)
          .map((entry) => {
            const stats = index.termStats(entry.term);
            return {
              term: entry.term,
              distance: entry.distance,
              popularity: stats?.cf ?? 0,
              df: stats?.df ?? 0,
            };
          })
          .filter((entry) => entry.term.length > 0)
          .sort((left, right) =>
            left.distance - right.distance ||
            right.popularity - left.popularity ||
            (left.term < right.term ? -1 : left.term > right.term ? 1 : 0)
          )
          .slice(0, limit)
          .map((entry) => entry.term);
        if (query.length === 0) {
          assert.deepEqual(index.suggest(query, { maxDistance, limit }), []);
          continue;
        }
        assert.deepEqual(
          index.suggest(query, { maxDistance, limit, method: "metric" }),
          brute,
        );
        assert.deepEqual(
          index.suggest(query, { maxDistance, limit, method: "shift-or" }),
          brute,
        );
        assert.deepEqual(
          index.suggest(query, { maxDistance, limit, method: "auto" }),
          brute,
        );
      }
    }
  }
  const detailed = index.suggestDetailed("sufix", { maxDistance: 1, limit: 1 });
  assert.equal(detailed[0]?.term, "suffix");
  assert.equal(detailed[0]?.distance, 1);
  assert.equal(detailed.length, 1);
  assert.deepEqual(index.suggest("SUFIX", { maxDistance: 1 }).slice(0, 1), ["suffix"]);
  assert.deepEqual(index.suggest("sufix", 1).slice(0, 1), ["suffix"]);
  assert.throws(() => index.suggest(42 as unknown as string), TypeError);
  assert.throws(() => index.suggest("x", { maxDistance: -1 }), RangeError);
  assert.throws(() => index.suggest("x", { limit: 1.5 }), RangeError);
  assert.throws(
    () => index.suggest("x", { method: "other" as unknown as "metric" }),
    TypeError,
  );
});

test("minhash helpers estimate Jaccard and MinHashLSH finds candidate pairs", () => {
  assert.deepEqual(shingles("a b c d", 2), ["a b", "b c", "c d"]);
  assert.deepEqual(shingles(["a", "b"], 5), ["a b"]);
  assert.deepEqual(shingles("", 5), []);
  assert.deepEqual(shingles("a a a", 2), ["a a"]);
  assert.equal(jaccardSimilarity(new Set([1, 2]), new Set([2, 3])), 1 / 3);
  assert.equal(jaccardSimilarity(new Set(), new Set()), 1);

  const setA = new Set(shingles("a b c d e f g h i j", 3));
  const setB = new Set(shingles("a b c d e f g h i k", 3));
  const exact = jaccardSimilarity(setA, setB);
  const signatureA = minhashSignature(setA, 200, 7);
  const signatureB = minhashSignature(setB, 200, 7);
  const estimated = minhashSimilarity(signatureA, signatureB);
  assert.ok(Math.abs(estimated - exact) < 0.15, `${estimated} vs ${exact}`);
  const emptySignature = minhashSignature([], 4, 7);
  assert.deepEqual([...emptySignature], [0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff]);
  assert.throws(() => minhashSignature([], 0), RangeError);
  assert.throws(() => minhashSimilarity([1], [1, 2]), RangeError);

  const lsh = new MinHashLSH<number>({ bands: 4, rows: 2 });
  const sig = (values: number[]): Uint32Array => Uint32Array.from(values);
  lsh.insert(1, sig([1, 2, 3, 4, 5, 6, 7, 8]));
  lsh.insert(2, sig([1, 2, 9, 9, 5, 6, 7, 8]));
  lsh.insert(3, sig([9, 9, 9, 9, 9, 9, 9, 9]));
  assert.equal(lsh.size, 3);
  assert.equal(lsh.isEmpty(), false);
  assert.equal(lsh.validate(), true);
  assert.deepEqual(lsh.query(sig([1, 2, 3, 4, 0, 0, 0, 0])), [1, 2]);
  assert.deepEqual(lsh.candidatePairs(), [[1, 2], [2, 3]]);
  assert.throws(() => lsh.insert(1, sig([0, 0, 0, 0, 0, 0, 0, 0])), RangeError);
  assert.throws(() => lsh.insert(4, sig([1, 2])), RangeError);
  assert.throws(
    () => lsh.insert(5, [0, 0, 0, 0, -1, 0, 0, 0]),
    RangeError,
  );
  lsh.clear();
  assert.equal(lsh.size, 0);
  assert.equal(lsh.isEmpty(), true);
  assert.equal(lsh.validate(), true);
  assert.deepEqual(lsh.candidatePairs(), []);
});

test("nearDuplicate detection clusters copies and respects options", () => {
  const base = "the quick brown fox jumps over the lazy dog near the river bank";
  const documents = [
    { id: "orig", text: base },
    { id: "copy", text: base },
    { id: "near", text: `${base} in the morning` },
    { id: "far", text: "completely different material about databases and indexes" },
    { id: "empty", text: "" },
  ];
  const index = TextRetrievalIndex.build(documents);
  assert.deepEqual(
    index.nearDuplicates({ shingle: 3, bands: 10, threshold: 0.5 }),
    [["orig", "copy", "near"]],
  );
  const clustersWithSingletons = index.nearDuplicates({
    shingle: 3,
    bands: 10,
    threshold: 0.5,
    includeSingletons: true,
  });
  assert.deepEqual(clustersWithSingletons, [
    ["orig", "copy", "near"],
    ["far"],
    ["empty"],
  ]);
  const pairs = index.nearDuplicatePairs({ shingle: 3, bands: 10, threshold: 0.5 });
  assert.deepEqual(pairs.map((pair) => [pair.a, pair.b]), [
    ["orig", "copy"],
    ["orig", "near"],
    ["copy", "near"],
  ]);
  assert.equal(pairs[0]?.jaccard, 1);
  assert.ok((pairs[1]?.jaccard ?? 0) > 0.5);
  assert.ok((pairs[1]?.estimatedSimilarity ?? 0) > 0.4);

  const strict = index.nearDuplicates({
    shingle: 3,
    bands: 10,
    threshold: 0.99,
  });
  assert.deepEqual(strict, [["orig", "copy"]]);

  const unverified = index.nearDuplicates({
    shingle: 3,
    bands: 10,
    threshold: 0.5,
    verify: false,
  });
  assert.ok(unverified.length >= 1);

  const aliases = index.nearDuplicates({
    shingleSize: 3,
    bands: 10,
    hashes: 40,
    threshold: 0.5,
  });
  assert.deepEqual(aliases, [["orig", "copy", "near"]]);

  assert.throws(() => index.nearDuplicates({ shingle: 0 }), RangeError);
  assert.throws(() => index.nearDuplicates({ threshold: 2 }), RangeError);
  assert.throws(
    () => index.nearDuplicates({ bands: 0 }),
    RangeError,
  );
  assert.throws(
    () => index.nearDuplicates({ verify: "yes" as unknown as boolean }),
    TypeError,
  );
});

test("index lifecycle: add, remove, clear, validate, stats, and serialization", () => {
  const options = {
    caseSensitive: false,
    positions: true,
    stopWords: ["the", "a"],
    minTokenLength: 2,
    postingBlockSize: 3,
    k1: 1.1,
    b: 0.6,
    seed: 99,
  };
  const index = new TextRetrievalIndex(options);
  index.addDocument({ id: "one", text: "The quick brown fox" });
  index.addDocument("quick quick fox");
  assert.deepEqual(index.documentIds(), ["one", 0]);
  assert.equal(index.getDocument("one")?.length, 3);
  assert.equal(index.getDocument("missing"), undefined);
  assert.equal(index.hasDocument(0), true);
  assert.equal(index.hasTerm("quick"), true);
  assert.equal(index.hasTerm("the"), false);
  assert.equal(index.termStats("quick")?.df, 2);
  assert.equal(index.termStats("quick")?.cf, 3);
  assert.equal(index.postings("quick").length, 2);
  assert.equal(index.postingList("quick")?.length, 2);
  assert.deepEqual(index.terms("qu"), ["quick"]);
  assert.equal(index.validate(), true);

  const iterator = index[Symbol.iterator]();
  assert.equal(iterator.next().value?.id, "one");
  index.addDocument("a new document");
  assert.throws(() => iterator.next(), ConcurrentModificationError);
  assert.equal(index.validate(), true);

  const saved = index.serialize();
  const restored = TextRetrievalIndex.deserialize(saved);
  assert.equal(restored.validate(), true);
  assert.deepEqual(restored.toArray(), index.toArray());
  assert.deepEqual(restored.search("quick fox"), index.search("quick fox"));
  assert.equal(restored.k1, 1.1);
  assert.equal(restored.b, 0.6);
  assert.deepEqual(restored.suggest("quik"), index.suggest("quik"));
  assert.deepEqual(restored.complete("qu", 5), index.complete("qu", 5));
  assert.equal(restored.serialize(), saved);

  const overridden = TextRetrievalIndex.deserialize(saved, {
    stopWords: false,
    positions: false,
    minTokenLength: 1,
  });
  assert.equal(overridden.positional, false);
  assert.equal(overridden.hasTerm("the"), true);
  assert.throws(() => overridden.phrase("quick fox"), UnsupportedError);
  assert.equal(overridden.validate(), true);

  assert.equal(index.removeDocument("missing"), false);
  assert.equal(index.removeDocument("one"), true);
  assert.equal(index.removeDocument("one"), false);
  assert.equal(index.hasDocument("one"), false);
  assert.equal(index.validate(), true);
  assert.equal(index.delete(0), true);
  assert.equal(index.validate(), true);
  const newDoc = index.addDocument("quick brown new").getDocument(index.documentIds().at(-1) as number);
  assert.ok(newDoc !== undefined);
  assert.equal(index.validate(), true);

  const stats = index.stats();
  assert.equal(stats.documentCount, index.documentCount);
  assert.equal(stats.termCount, index.vocabularySize);
  assert.equal(stats.postingCount, index.postingCount);
  assert.equal(stats.tokenCount, index.tokenCount);
  assert.equal(stats.totalTermFrequency, index.tokenCount);
  assert.equal(stats.averageDocumentLength, index.averageDocumentLength);
  assert.ok(stats.encodedBits > 0);
  assert.ok(stats.bitsPerPosting > 0);
  assert.ok(stats.minDocumentLength <= stats.maxDocumentLength);
  assert.equal(stats.postingBlockSize, 3);

  index.clear();
  assert.equal(index.size, 0);
  assert.equal(index.documentCount, 0);
  assert.equal(index.vocabularySize, 0);
  assert.equal(index.postingCount, 0);
  assert.equal(index.tokenCount, 0);
  assert.equal(index.validate(), true);

  assert.throws(() => index.addDocument(42 as unknown as string), TypeError);
  assert.throws(() => index.addDocument({ id: "", text: "x" }), TypeError);
  index.addDocument({ id: "dup", text: "x" });
  assert.throws(() => index.addDocument({ id: "dup", text: "y" }), TypeError);
  assert.throws(
    () => index.addDocuments("not an array" as unknown as string[]),
    TypeError,
  );
  assert.throws(
    () => index.addDocuments([{ id: "a", text: "x" }, { id: "a", text: "y" }]),
    TypeError,
  );

  const custom = new TextRetrievalIndex({
    tokenizer: (text) => text.split("|"),
  });
  custom.addDocument("alpha|beta");
  assert.deepEqual(custom.conjunctive("alpha|beta"), [0]);
  assert.throws(() => custom.serialize(), UnsupportedError);
  assert.equal(custom.validate(), true);
  assert.throws(() => TextRetrievalIndex.deserialize('{"type":"Wrong"}'), TypeError);
  assert.throws(() => TextRetrievalIndex.deserialize("not json"), TypeError);
  assert.throws(
    () => new TextRetrievalIndex(42 as unknown as Record<string, never>),
    TypeError,
  );
  assert.throws(
    () => new TextRetrievalIndex({ positions: "yes" as unknown as boolean }),
    TypeError,
  );
  assert.throws(() => new TextRetrievalIndex({ postingBlockSize: 0 }), RangeError);
  assert.throws(() => new TextRetrievalIndex({ k1: -1 }), RangeError);
  assert.throws(() => new TextRetrievalIndex({ seed: Number.NaN }), TypeError);
});
