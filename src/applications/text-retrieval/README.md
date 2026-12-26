# applications/text-retrieval — text retrieval solver

A stateful text-retrieval solver for the A10 application: an inverted index with Elias-Fano
posting blocks, positional phrase search, BM25 ranked queries (WAND and MaxScore), autocomplete,
spelling correction, and minhash near-duplicate detection. It composes the library's succinct,
trie, heap, metric-tree, hashing, and string-search structures.

```js
import { Index } from 'ds-app/applications/text-retrieval';

const documents = [
  { id: 'a', text: 'suffix arrays are data structures for text retrieval and search' },
  { id: 'b', text: 'a suffix array stores every suffix of a text' },
  { id: 'c', text: 'a suffix array stores every suffix of a text' },
];
const index = Index.build(documents, { positions: true });

index.search('data structures', { topK: 10 });   // [{ doc: 'a', score }]
index.search('suffix array', { mode: 'and' });   // [{ doc: 'b', score }, ...]
index.phrase('"suffix array"');                  // ['b', 'c']
index.conjunctive('suffix array');               // ['b', 'c']
index.complete('suff', 5);                       // ['suffix', 'suffixes', ...]
index.suggest('sufix');                          // ['suffix']
index.nearDuplicates({ shingle: 5, bands: 20 }); // [['b', 'c']]
index.validate();                                // true
```

## Contract

### Documents and tokenization

`DocId` is a non-empty string or finite number. `DocumentInput` is a string (an auto-assigned
numeric id is used) or `{ id?, text }`. Duplicate ids throw `TypeError` before the index changes.
Documents iterate in insertion order; `IndexedDocument` is `{ id, text, length }` where `length`
is the analyzed token count.

`tokenize(text, options?)` extracts Unicode letter/number runs with internal apostrophes. Options:

- `caseSensitive?: boolean` — default `false` (tokens are case-folded one code point at a time,
  preserving UTF-16 length).
- `tokenizer?: (text) => Iterable<string>` — custom tokenizer; its output is still filtered.
- `stopWords?: Iterable<string> | false` — words removed after folding.
- `minTokenLength?: number`, `maxTokenLength?: number` — code-point length bounds, defaults `1`
  and `Infinity`.

The same analyzer is applied to documents and query text. Exported helpers: `tokenize`,
`foldTerm`, `tokenizeResolved`.

### `TextRetrievalIndex` (aliases `Index`, `InvertedIndex`, `SearchIndex`, `TextRetrievalSolver`, `RetrievalSolver`)

Extends `ContainerBase<IndexedDocument>`: `size`/`documentCount` is the number of active
documents, `isEmpty`, `toArray`/`documents`, fail-fast `[Symbol.iterator]`, `clear`, `serialize`,
`deserialize`, and `validate`.

| Member | Semantics |
|--------|-----------|
| `constructor(options?)`, `static build(documents, options?)`, `build(documents)` | Creates or reloads the index. Index options: tokenization options plus `positions` (default `true`), `postingBlockSize` (default `128`), default BM25 `k1`/`b`, and minhash `seed`. |
| `addDocument` / `insertDocument` / `add`, `addDocuments` / `addAll`, `removeDocument` / `deleteDocument` / `delete` | Document edits. Batch insertion encodes each affected posting list once; removal maintains term statistics and drops terms whose posting list becomes empty. |
| `getDocument` / `document`, `hasDocument`, `documentIds`, `documentCount`, `size`, `toArray`, `documents` | Document lookup and snapshots. |
| `terms(prefix?)`, `vocabulary`, `vocabularySize` / `termCount`, `hasTerm`, `termStats`, `allTermStats`, `postingList`, `postings` | Dictionary and posting inspection. `TermStats` reports `{ term, df, cf, maxTf }`. |
| `dictionary` | The underlying Part 22 `CompressedTrie<number>` mapping normalized terms to record ids. |
| `search(query, options?)` / `query` | BM25 search returning `{ doc, score }[]` sorted by descending score, ties by document order. Options: `topK` (default `10`, `Infinity` allowed), `mode: "or" \| "and"` (default `"or"`), `algorithm: "wand" \| "maxscore" \| "exhaustive"` (default `"wand"`), `k1`, `b`, `minScore`. Repeated query terms weight their contributions by query frequency. |
| `conjunctive(query)` / `intersect` | Documents containing every query term, in document order, via leapfrog intersection over `nextGEQ`. |
| `phrase(query, options?)` / `phraseSearch` | Documents containing the terms in adjacent token positions; `options` is `{ topK? }` or a numeric limit; balanced surrounding quotes are stripped. Requires `positions: true`, otherwise throws `UnsupportedError`. |
| `complete(prefix, limitOrOptions?)` / `autocomplete`, `completeWithStats` | Top prefix completions ranked by collection frequency (`cf`), ties lexicographic. Number argument is the limit (default `10`); object form accepts `{ limit }`. `completeWithStats` returns `{ term, popularity, df }[]`. |
| `suggest(term, options?)` / `suggestDetailed` | Vocabulary terms within Levenshtein `maxDistance` (default `2`), ranked by distance, then popularity, then lexicographic; `limit` defaults to `10`. Options: `{ maxDistance?, limit?, method?: "metric" \| "shift-or" \| "auto" }`; a number argument is `maxDistance`. `"auto"` switches to Shift-Or above 4096 terms. |
| `nearDuplicates(options?)`, `nearDuplicatePairs(options?)` | Near-duplicate clusters (`DocId[][]`) and accepted pairs (`{ a, b, estimatedSimilarity, jaccard }`). Options: `shingle` / `shingleSize` (default `5`), `bands` (`20`), `rows` (`5`), `hashes` (when `rows` is omitted, `floor(hashes / bands)`), `threshold` (`0.5`), `seed`, `verify` (`true`), `includeSingletons` (`false`). |
| `indexStats` / `stats()`, `bitsPerPosting()`, `averageDocumentLength`, `tokenCount`, `postingCount` | Encoding and collection statistics (`IndexStats`). |
| `validate()`, `serialize()`, `TextRetrievalIndex.deserialize(json, options?)` | Invariant check, JSON round trip of options and documents, and lazy rebuild. Custom tokenizer functions cannot be serialized (`UnsupportedError`). |

### `PostingList`

Immutable compressed posting list for one term. Documents are strictly increasing internal ids
in fixed-size blocks; within a block, document offsets from the block's first document are stored
in a Part 26 `EliasFanoSequence`, while frequencies and gap-encoded token positions are stored as
variable-byte integers.

- `PostingList.fromEntries(entries, { positions?, blockSize? })` — validates, sorts, and encodes.
  Duplicate document ids throw `RangeError`; position count must equal frequency.
- `length` / `size`, `positional`, `bitSize`, `bitsPerPosting`, `blockCount`, `blockSize`,
  `isEmpty()`.
- `docAt(i)`, `frequencyAt(i)`, `positionsAt(i)`, `get(i)`, `select(k)`, `toArray()`, `[Symbol.iterator]`.
- `lowerBound(doc)` — ordinal of the first document at least `doc`; `nextGEQ(doc)` — that document
  id, or `undefined`; `nextPostingGEQ(doc)` — that posting.
- `withEntry(entry)` and `withoutDoc(doc)` — return updated lists without mutating the receiver.
- `validate()` — verifies block structure, Elias-Fano encodings, statistics, and decoded values.

### BM25 helpers

- `bm25Idf(df, docCount)` — `ln(1 + (N - df + 0.5) / (df + 0.5))` (the Lucene non-negative form).
- `bm25TermScore(tf, docLength, avgDocLength, idf, k1 = 1.2, b = 0.75)` —
  `idf · tf · (k1 + 1) / (tf + k1 · (1 - b + b · docLength / avgDocLength))`.
- `bm25Score(tf, docLength, avgDocLength, df, docCount, k1?, b?)` — combines both.
- `BM25` — validates and stores `k1` and `b`, exposing `idf`, `termScore`, and `score`.

### Minhash and LSH helpers

- `shingles(input, width = 5, tokenizerOptions?)` — unique word shingles; string input is tokenized
  first, token arrays are used directly; documents shorter than `width` produce one shingle.
- `jaccardSimilarity(a, b)` — exact Jaccard; two empty sets score `1`.
- `minhashSignature(shingleValues, hashCount, seed?)` — deterministic `Uint32Array` of minimum
  hashed values (empty set gives `0xffffffff` slots).
- `minhashSimilarity(a, b)` — fraction of equal slots.
- `MinHashLSH<T>` — banded LSH over Part 8 `HashMap<string, T[]>` buckets: `bands`, `rows`,
  `signatureLength`, `insert(key, signature)`, `query(signature)`, `candidatePairs()`, `size`,
  `isEmpty()`, `clear()`, `validate()`.

### Levenshtein helpers

`levenshtein(a, b)` (aliases `editDistance`, `levenshteinDistance`) computes exact edit distance
with prefix/suffix trimming; `encodeWordVector(term, dimensions)` and `vectorLevenshtein(a, b)`
encode words as fixed-length metric points for Part 15 indexes.

## Solver performance

`N` documents, `V` vocabulary terms, `P` postings, `L` tokens, `T` query terms, `k` results, `m`
matching completions, `C` candidate LSH pairs, `s` signature length, `E` edit-distance work.

| Operation | Time | Notes |
|-----------|------|-------|
| `build` / `addDocuments` | O(L + P log(df) per touched term) | Batch collection then one encode per affected term |
| `addDocument` | O(P_term) per term | Re-encodes affected posting lists |
| `removeDocument` | O(P_term) per term | Recomputes cf/maxTf from the affected lists |
| Posting `nextGEQ` / `lowerBound` | O(log blocks + log(span / blockSize)) | Block binary search plus Elias-Fano lower bound |
| `search` conjunctive (`mode: "and"`) | O(shortest list · log(longest / shortest) + candidates log k) | Leapfrog intersection and top-k heap |
| `search` disjunctive WAND | O(scored docs + skipped cursors · log blocks) + O(candidates log k) | Per-term upper bounds prune documents that cannot enter top-k |
| `search` disjunctive MaxScore | O(scored docs from essential lists + non-essential seeks) + O(candidates log k) | Essential prefix shrinks as the threshold rises |
| `phrase` | O(shortest list · log(longest / shortest) + matched positions · phrase length) | Document intersection then sorted-position checks |
| `complete` | O(prefix length + visited trie nodes · log heap) | Best-first search with per-node popularity bounds |
| `suggest` (metric) | O(V log V) tree build per vocabulary change, then expected O(log V) probes | Part 15 `MetricTree` over Levenshtein distance |
| `suggest` (shift-or) | O(V · query length) | Part 35 `ShiftOr` approximate prefilter plus exact verification |
| `nearDuplicates` / `nearDuplicatePairs` | O(N · s · shingle set + C · shingle set) | Minhash signatures, LSH banding, exact verification; small collections add all-pairs candidates |
| `validate` | O(N + V + P + live caches) | Checks maps, trie, postings, statistics, and cached structures |
| `serialize` / `deserialize` | O(L) / O(L + P) | Documents and options only; derived structures rebuild lazily |
| Space | O(L + P · (2 + log(span / df)) bits + V) | Encoded posting blocks plus document text and dictionaries |

## Algorithms

- **Inverted index.** Analyzed tokens produce per-term posting entries. Posting ids are chunked
  into blocks; each block stores document offsets in a Part 26 `EliasFanoSequence` and encodes
  frequencies and position gaps as variable-byte integers. The dictionary is a Part 22
  `CompressedTrie`, which also supports lexicographic prefix enumeration.
- **Ranked search.** BM25 scores use collection document frequencies and per-document lengths. A
  Part 6 `BinaryHeap` maintains the current top `k` as a min-heap whose root is the worst kept
  result. WAND advances terms by pivoting on cumulative max scores; MaxScore splits terms by max
  score into essential and non-essential lists; `"exhaustive"` is the direct reference path.
- **Conjunctive and phrase search.** Leapfrogging repeatedly seeks cursors to the largest current
  document id until all cursors agree. Phrase queries then check that each later term occurs at
  `start + offset` using binary search over its sorted positions.
- **Autocomplete.** A character trie stores each node's maximum collection frequency and
  lexicographically smallest best term. A best-first `BinaryHeap` expands only nodes whose bound
  can still enter the top `k`, so prefix completion avoids walking the entire subtree.
- **Spelling correction.** Vocabulary terms are encoded as fixed-length vectors (length plus
  Unicode code points, zero-padded). A Part 15 `MetricTree` prunes radius queries by the triangle
  inequality over Levenshtein distance; the Shift-Or path uses Part 35's bit-parallel approximate
  matcher as a candidate filter and verifies with exact Levenshtein.
- **Near duplicates.** Documents become sets of word shingles, deterministic minhash signatures,
  and banded Part 8 `HashMap` LSH buckets. Candidate pairs are estimated by signature agreement
  and, by default, verified with exact Jaccard similarity, then linked into clusters with a
  path-compressed union-find.

## Validation and benchmarks

- `tests/unit/text-retrieval.test.ts` covers the A10 example; tokenization edge cases; posting
  block encoding, seeks, updates, and validation; BM25 formula helpers; differential tests of
  WAND, MaxScore, exhaustive, conjunctive, and phrase search against a brute-force reference with
  random collections and queries; autocomplete against exact ranking; metric and Shift-Or spelling
  suggestions against brute-force Levenshtein; minhash estimates and LSH validation; near-duplicate
  clustering and options; lifecycle edits, cache validation, serialization round trips, and error
  handling.
- `npm run benchmark:text-retrieval` (default 1,500 documents, 4,000 terms, 70 tokens per document)
  reports build time and bits per posting, conjunctive/WAND/MaxScore/phrase/autocomplete/suggest
  throughput, and the near-duplicate scan time. Pass document, vocabulary, and document-length
  counts as arguments to resize.
- `npm run build` discovers `applications/text-retrieval` automatically and emits its subpath build
  and declarations.
