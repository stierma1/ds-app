import {
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  readObject,
  readString,
  serializeRecord,
  UnsupportedError,
} from "../../core/index.ts";
import { BinaryHeap } from "../../heaps/index.ts";
import { MetricTree } from "../../spatial/index.ts";
import { ShiftOr } from "../../string-search/index.ts";
import { CompressedTrie } from "../../tries/index.ts";
import { BM25, bm25Idf, bm25TermScore } from "./bm25.ts";
import { CompletionTrie } from "./completion.ts";
import {
  encodeWordVector,
  levenshtein,
  vectorLevenshtein,
} from "./edit-distance.ts";
import {
  jaccardSimilarity,
  minhashSignature,
  minhashSimilarity,
  MinHashLSH,
  shingles,
} from "./minhash.ts";
import { PostingList } from "./posting-list.ts";
import {
  foldTerm,
  resolveTokenizeOptions,
  tokenizeResolved,
} from "./tokenization.ts";
import type { ResolvedTokenizeOptions } from "./tokenization.ts";
import type {
  CompleteOptions,
  CompletionSuggestion,
  DocId,
  DocumentInput,
  EditSuggestion,
  IndexedDocument,
  IndexStats,
  NearDuplicateOptions,
  NearDuplicatePair,
  PhraseOptions,
  Posting,
  SearchAlgorithm,
  SearchMode,
  SearchOptions,
  SearchResult,
  SuggestMethod,
  SuggestOptions,
  TermStats,
  TextRetrievalOptions,
  TokenizeOptions,
} from "./types.ts";

interface InternalDocument {
  readonly internalId: number;
  readonly id: DocId;
  readonly text: string;
  readonly length: number;
}

interface TermRecord {
  readonly term: string;
  readonly list: PostingList;
  readonly cf: number;
  readonly maxTf: number;
  readonly active: boolean;
}

interface ResolvedIndexOptions {
  readonly tokenize: ResolvedTokenizeOptions;
  readonly positions: boolean;
  readonly postingBlockSize: number;
  readonly k1: number;
  readonly b: number;
  readonly seed: number;
}

interface ResolvedSearchOptions {
  readonly topK: number;
  readonly mode: SearchMode;
  readonly algorithm: SearchAlgorithm;
  readonly k1: number;
  readonly b: number;
  readonly minScore: number;
}

interface ResolvedSuggestOptions {
  readonly maxDistance: number;
  readonly limit: number;
  readonly method: SuggestMethod;
}

interface ResolvedNearDuplicateOptions {
  readonly shingle: number;
  readonly bands: number;
  readonly rows: number;
  readonly threshold: number;
  readonly seed: number;
  readonly verify: boolean;
  readonly includeSingletons: boolean;
}

function hasIterator(value: unknown): value is Iterable<unknown> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as Iterable<unknown>)[Symbol.iterator] === "function"
  );
}

function validateDocId(value: unknown, name: string): DocId {
  if (typeof value === "string") {
    if (value.length === 0) {
      throw new TypeError(`${name} must be a non-empty string or a finite number`);
    }
    return value;
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  throw new TypeError(`${name} must be a non-empty string or a finite number`);
}

function parseDocumentInput(
  input: DocumentInput,
  name: string,
): { id: DocId | undefined; text: string } {
  if (typeof input === "string") {
    return { id: undefined, text: input };
  }
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError(`${name} must be a string or { id?, text } object`);
  }
  const id = input.id === undefined
    ? undefined
    : validateDocId(input.id, `${name}.id`);
  if (typeof input.text !== "string") {
    throw new TypeError(`${name}.text must be a string`);
  }
  return { id, text: input.text };
}

function resolveIndexOptions(
  options: TextRetrievalOptions | undefined,
): ResolvedIndexOptions {
  if (
    options !== undefined &&
    (options === null || typeof options !== "object" || Array.isArray(options))
  ) {
    throw new TypeError("TextRetrievalIndex options must be an object");
  }
  const raw = options ?? {};
  const tokenize = resolveTokenizeOptions(raw, "TextRetrievalIndex options");
  const positions = raw.positions ?? true;
  if (typeof positions !== "boolean") {
    throw new TypeError("positions must be a boolean");
  }
  const postingBlockSize = raw.postingBlockSize ?? 128;
  if (!Number.isInteger(postingBlockSize) || postingBlockSize < 1) {
    throw new RangeError("postingBlockSize must be a positive integer");
  }
  const bm25 = new BM25({ k1: raw.k1, b: raw.b });
  const seed = raw.seed ?? 0x51ed270b;
  if (typeof seed !== "number" || !Number.isFinite(seed)) {
    throw new TypeError("seed must be a finite number");
  }
  return {
    tokenize,
    positions,
    postingBlockSize,
    k1: bm25.k1,
    b: bm25.b,
    seed: seed >>> 0,
  };
}

function resolveSearchOptions(
  options: SearchOptions | undefined,
  defaults: ResolvedIndexOptions,
): ResolvedSearchOptions {
  if (
    options !== undefined &&
    (options === null || typeof options !== "object" || Array.isArray(options))
  ) {
    throw new TypeError("search options must be an object");
  }
  const raw = options ?? {};
  const topK = raw.topK ?? 10;
  if (
    typeof topK !== "number" ||
    (topK !== Infinity && (!Number.isInteger(topK) || topK < 0))
  ) {
    throw new RangeError("topK must be a non-negative integer or Infinity");
  }
  const mode = raw.mode ?? "or";
  if (mode !== "or" && mode !== "and") {
    throw new TypeError('mode must be "or" or "and"');
  }
  const algorithm = raw.algorithm ?? "wand";
  if (
    algorithm !== "wand" && algorithm !== "maxscore" &&
    algorithm !== "exhaustive"
  ) {
    throw new TypeError(
      'algorithm must be "wand", "maxscore", or "exhaustive"',
    );
  }
  const bm25 = new BM25({
    k1: raw.k1 ?? defaults.k1,
    b: raw.b ?? defaults.b,
  });
  const minScore = raw.minScore ?? -Infinity;
  if (typeof minScore !== "number" || Number.isNaN(minScore)) {
    throw new TypeError("minScore must be a number");
  }
  return {
    topK,
    mode,
    algorithm,
    k1: bm25.k1,
    b: bm25.b,
    minScore,
  };
}

function resolveSuggestOptions(
  input: SuggestOptions | number | undefined,
): ResolvedSuggestOptions {
  let raw: SuggestOptions;
  if (typeof input === "number") {
    raw = { maxDistance: input };
  } else if (input === undefined) {
    raw = {};
  } else if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError("suggest options must be an object or a max distance");
  } else {
    raw = input;
  }
  const maxDistance = raw.maxDistance ?? 2;
  if (!Number.isInteger(maxDistance) || maxDistance < 0) {
    throw new RangeError("maxDistance must be a non-negative integer");
  }
  const limit = raw.limit ?? 10;
  if (!Number.isInteger(limit) || limit < 0) {
    throw new RangeError("limit must be a non-negative integer");
  }
  const method = raw.method ?? "metric";
  if (method !== "metric" && method !== "shift-or" && method !== "auto") {
    throw new TypeError('method must be "metric", "shift-or", or "auto"');
  }
  return { maxDistance, limit, method };
}

function resolveNearDuplicateOptions(
  options: NearDuplicateOptions | undefined,
  defaultSeed: number,
): ResolvedNearDuplicateOptions {
  if (
    options !== undefined &&
    (options === null || typeof options !== "object" || Array.isArray(options))
  ) {
    throw new TypeError("nearDuplicates options must be an object");
  }
  const raw = options ?? {};
  const shingle = raw.shingle ?? raw.shingleSize ?? 5;
  if (!Number.isInteger(shingle) || shingle < 1) {
    throw new RangeError("shingle width must be a positive integer");
  }
  const bands = raw.bands ?? 20;
  if (!Number.isInteger(bands) || bands < 1) {
    throw new RangeError("bands must be a positive integer");
  }
  let rows: number;
  if (raw.rows !== undefined) {
    rows = raw.rows;
  } else if (raw.hashes !== undefined) {
    if (!Number.isInteger(raw.hashes) || raw.hashes < bands) {
      throw new RangeError("hashes must be an integer of at least bands");
    }
    rows = Math.max(1, Math.floor(raw.hashes / bands));
  } else {
    rows = 5;
  }
  if (!Number.isInteger(rows) || rows < 1) {
    throw new RangeError("rows must be a positive integer");
  }
  const threshold = raw.threshold ?? 0.5;
  if (
    typeof threshold !== "number" || !Number.isFinite(threshold) ||
    threshold < 0 || threshold > 1
  ) {
    throw new RangeError("threshold must be a finite number in [0, 1]");
  }
  const seed = raw.seed ?? defaultSeed;
  if (typeof seed !== "number" || !Number.isFinite(seed)) {
    throw new TypeError("seed must be a finite number");
  }
  const verify = raw.verify ?? true;
  if (typeof verify !== "boolean") {
    throw new TypeError("verify must be a boolean");
  }
  const includeSingletons = raw.includeSingletons ?? false;
  if (typeof includeSingletons !== "boolean") {
    throw new TypeError("includeSingletons must be a boolean");
  }
  return {
    shingle,
    bands,
    rows,
    threshold,
    seed: seed >>> 0,
    verify,
    includeSingletons,
  };
}

/** Leaf cursor over one posting list. */
class PostingCursor {
  readonly term: string;
  readonly list: PostingList;
  index = 0;

  constructor(term: string, list: PostingList) {
    this.term = term;
    this.list = list;
  }

  doc(): number | undefined {
    return this.index < this.list.length ? this.list.docAt(this.index) : undefined;
  }

  frequency(): number {
    return this.list.frequencyAt(this.index);
  }

  positions(): number[] {
    return this.list.positionsAt(this.index);
  }

  next(): void {
    this.index++;
  }

  seek(doc: number): void {
    if (this.index >= this.list.length) {
      return;
    }
    const current = this.list.docAt(this.index);
    if (current >= doc) {
      return;
    }
    this.index = Math.max(this.index, this.list.lowerBound(doc));
  }
}

class TermCursor extends PostingCursor {
  readonly idf: number;
  readonly weight: number;
  readonly maxScore: number;

  constructor(
    term: string,
    list: PostingList,
    idf: number,
    weight: number,
    maxScore: number,
  ) {
    super(term, list);
    this.idf = idf;
    this.weight = weight;
    this.maxScore = maxScore;
  }

  score(
    docLength: number,
    avgDocLength: number,
    k1: number,
    b: number,
  ): number {
    return this.weight *
      bm25TermScore(
        this.frequency(),
        docLength,
        avgDocLength,
        this.idf,
        k1,
        b,
      );
  }
}

interface InternalScored {
  readonly doc: number;
  readonly score: number;
}

function compareWorstFirst(left: InternalScored, right: InternalScored): number {
  if (left.score !== right.score) {
    return left.score - right.score;
  }
  return right.doc - left.doc;
}

function considerScored(
  heap: BinaryHeap<InternalScored>,
  candidate: InternalScored,
  topK: number,
  minScore: number,
): void {
  if (candidate.score < minScore) {
    return;
  }
  if (heap.size < topK) {
    heap.push(candidate);
    return;
  }
  const worst = heap.peek() as InternalScored;
  if (
    candidate.score > worst.score ||
    (candidate.score === worst.score && candidate.doc < worst.doc)
  ) {
    heap.pop();
    heap.push(candidate);
  }
}

function heapResults(heap: BinaryHeap<InternalScored>): InternalScored[] {
  return heap.toArray().sort((left, right) =>
    right.score - left.score || left.doc - right.doc
  );
}

type DocLengthLookup = (doc: number) => number;

function searchWand(
  cursors: TermCursor[],
  topK: number,
  minScore: number,
  avgDocLength: number,
  k1: number,
  b: number,
  docLength: DocLengthLookup,
): InternalScored[] {
  const heap = new BinaryHeap<InternalScored>(compareWorstFirst);
  let threshold = 0;
  while (true) {
    const active = cursors.filter((cursor) => cursor.doc() !== undefined);
    if (active.length === 0) {
      break;
    }
    active.sort((left, right) =>
      (left.doc() as number) - (right.doc() as number)
    );
    let upper = 0;
    let pivotDoc = -1;
    let foundPivot = false;
    for (const cursor of active) {
      upper += cursor.maxScore;
      const doc = cursor.doc() as number;
      if (upper > threshold) {
        pivotDoc = doc;
        foundPivot = true;
        break;
      }
    }
    if (!foundPivot) {
      break;
    }
    const first = active[0] as TermCursor;
    if (first.doc() === pivotDoc) {
      let score = 0;
      for (const cursor of active) {
        if (cursor.doc() === pivotDoc) {
          score += cursor.score(docLength(pivotDoc), avgDocLength, k1, b);
        }
      }
      considerScored(heap, { doc: pivotDoc, score }, topK, minScore);
      for (const cursor of cursors) {
        if (cursor.doc() === pivotDoc) {
          cursor.next();
        }
      }
      threshold = heap.size >= topK
        ? (heap.peek() as InternalScored).score
        : 0;
    } else {
      first.seek(pivotDoc);
    }
  }
  return heapResults(heap);
}

function searchMaxScore(
  cursors: TermCursor[],
  topK: number,
  minScore: number,
  avgDocLength: number,
  k1: number,
  b: number,
  docLength: DocLengthLookup,
): InternalScored[] {
  const sorted = [...cursors].sort((left, right) =>
    right.maxScore - left.maxScore
  );
  const heap = new BinaryHeap<InternalScored>(compareWorstFirst);
  let threshold = 0;
  const length = sorted.length;
  while (true) {
    let suffix = 0;
    let essentialCount = length;
    for (let index = length - 1; index >= 0; index--) {
      const maxScore = (sorted[index] as TermCursor).maxScore;
      if (suffix + maxScore <= threshold) {
        suffix += maxScore;
        essentialCount = index;
      } else {
        break;
      }
    }
    if (essentialCount === 0) {
      break;
    }
    let candidateDoc = Infinity;
    for (let index = 0; index < essentialCount; index++) {
      const doc = (sorted[index] as TermCursor).doc();
      if (doc !== undefined && doc < candidateDoc) {
        candidateDoc = doc;
      }
    }
    if (candidateDoc === Infinity) {
      break;
    }
    let score = 0;
    for (let index = 0; index < length; index++) {
      const cursor = sorted[index] as TermCursor;
      cursor.seek(candidateDoc);
      if (cursor.doc() === candidateDoc) {
        score += cursor.score(
          docLength(candidateDoc),
          avgDocLength,
          k1,
          b,
        );
      }
    }
    considerScored(heap, { doc: candidateDoc, score }, topK, minScore);
    for (const cursor of sorted) {
      if (cursor.doc() === candidateDoc) {
        cursor.next();
      }
    }
    threshold = heap.size >= topK
      ? (heap.peek() as InternalScored).score
      : 0;
  }
  return heapResults(heap);
}

function searchExhaustive(
  cursors: TermCursor[],
  topK: number,
  minScore: number,
  avgDocLength: number,
  k1: number,
  b: number,
  docLength: DocLengthLookup,
): InternalScored[] {
  const scores = new Map<number, number>();
  for (const cursor of cursors) {
    while (cursor.doc() !== undefined) {
      const doc = cursor.doc() as number;
      const contribution = cursor.score(docLength(doc), avgDocLength, k1, b);
      scores.set(doc, (scores.get(doc) ?? 0) + contribution);
      cursor.next();
    }
  }
  const heap = new BinaryHeap<InternalScored>(compareWorstFirst);
  for (const [doc, score] of scores) {
    considerScored(heap, { doc, score }, topK, minScore);
  }
  return heapResults(heap);
}

function searchConjunctive(
  cursors: TermCursor[],
  topK: number,
  minScore: number,
  avgDocLength: number,
  k1: number,
  b: number,
  docLength: DocLengthLookup,
): InternalScored[] {
  const heap = new BinaryHeap<InternalScored>(compareWorstFirst);
  while (true) {
    let maxDoc = -1;
    let exhausted = false;
    for (const cursor of cursors) {
      const doc = cursor.doc();
      if (doc === undefined) {
        exhausted = true;
        break;
      }
      if (doc > maxDoc) {
        maxDoc = doc;
      }
    }
    if (exhausted) {
      break;
    }
    let allEqual = true;
    for (const cursor of cursors) {
      if ((cursor.doc() as number) < maxDoc) {
        cursor.seek(maxDoc);
        allEqual = false;
      }
    }
    if (allEqual) {
      let score = 0;
      for (const cursor of cursors) {
        score += cursor.score(docLength(maxDoc), avgDocLength, k1, b);
      }
      considerScored(heap, { doc: maxDoc, score }, topK, minScore);
      for (const cursor of cursors) {
        cursor.next();
      }
    }
  }
  return heapResults(heap);
}

function containsSorted(values: readonly number[], target: number): boolean {
  let low = 0;
  let high = values.length - 1;
  while (low <= high) {
    const middle = (low + high) >>> 1;
    const value = values[middle] as number;
    if (value === target) {
      return true;
    }
    if (value < target) {
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  return false;
}

function matchesPhrase(positionLists: readonly (readonly number[])[]): boolean {
  if (positionLists.length === 0) {
    return false;
  }
  if (positionLists.length === 1) {
    return (positionLists[0] as readonly number[]).length > 0;
  }
  const first = positionLists[0] as readonly number[];
  for (const start of first) {
    let matched = true;
    for (let offset = 1; offset < positionLists.length; offset++) {
      const target = start + offset;
      if (!containsSorted(positionLists[offset] as readonly number[], target)) {
        matched = false;
        break;
      }
    }
    if (matched) {
      return true;
    }
  }
  return false;
}

function readBoolean(
  record: Record<string, unknown>,
  key: string,
): boolean {
  const value = record[key];
  if (typeof value !== "boolean") {
    throw new TypeError(`${key} must be a boolean`);
  }
  return value;
}

function mergeDefinedOptions(
  serialized: TextRetrievalOptions,
  overrides: TextRetrievalOptions | undefined,
): TextRetrievalOptions {
  if (overrides === undefined) {
    return serialized;
  }
  if (
    overrides === null || typeof overrides !== "object" ||
    Array.isArray(overrides)
  ) {
    throw new TypeError("deserialize options must be an object");
  }
  const merged: Record<string, unknown> = { ...serialized };
  for (const [key, value] of Object.entries(overrides)) {
    if (value !== undefined) {
      merged[key] = value;
    }
  }
  return merged as TextRetrievalOptions;
}

interface ShingleDocument {
  readonly internalId: number;
  readonly externalId: DocId;
  readonly shingleSet: ReadonlySet<string>;
  readonly signature: Uint32Array;
}

/**
 * Stateful text-retrieval solver for a document collection.
 *
 * It composes the library's structures:
 *
 * - **Inverted index.** Analyzed terms map to compressed posting lists whose document ids are
 *   stored as Part 26 `EliasFanoSequence` blocks and whose frequencies and positions use
 *   variable-byte codes. The dictionary is a Part 22 `CompressedTrie`.
 * - **Ranked search.** BM25 scores documents; a Part 6 `BinaryHeap` holds the top `k`. Disjunctive
 *   queries use WAND or MaxScore with per-term upper bounds to skip documents that cannot enter the
 *   current top `k`; conjunctive queries use leapfrogging over `nextGEQ`.
 * - **Phrase queries.** Posting-list intersections are filtered by adjacent token positions.
 * - **Autocomplete.** A popularity-bounded trie is searched best-first with a Part 6 `BinaryHeap`,
 *   returning top prefix matches without traversing the whole subtree.
 * - **Spelling correction.** Vocabulary terms are encoded as fixed-length vectors in a Part 15
 *   `MetricTree` over Levenshtein distance; Part 35 `ShiftOr` provides an optional approximate
 *   prefilter over the vocabulary.
 * - **Near duplicates.** Word shingles feed deterministic minhash signatures; banded Part 8
 *   `HashMap` LSH buckets produce candidate pairs that are clustered after similarity filtering.
 *
 * The common container surface iterates over the stored documents in insertion order. Derived
 * completion, suggestion, and shingle structures are rebuilt lazily after a mutation.
 */
export class TextRetrievalIndex extends ContainerBase<IndexedDocument> {
  private readonly config: ResolvedIndexOptions;
  private readonly documentsByInternal = new Map<number, InternalDocument>();
  private readonly internalByDocId = new Map<DocId, number>();
  private nextInternalId = 0;
  private nextAutoId = 0;
  private readonly dictionaryTrie = new CompressedTrie<number>({
    alphabet: "unicode",
    caseSensitive: true,
  });
  private readonly termRecords: TermRecord[] = [];
  private activeTermCount = 0;
  private totalTokens = 0;
  private totalPostings = 0;
  private completionCache: CompletionTrie | null = null;
  private suggestCache:
    | { readonly tree: MetricTree<string>; readonly dimensions: number }
    | null = null;

  /** O(1): creates an empty index with the resolved options. */
  constructor(options: TextRetrievalOptions = {}) {
    super();
    this.config = resolveIndexOptions(options);
  }

  /** Builds an index from documents in one batch; shorthand for `new TextRetrievalIndex(options).addDocuments(documents)`. */
  static build(
    documents: Iterable<DocumentInput>,
    options: TextRetrievalOptions = {},
  ): TextRetrievalIndex {
    const index = new TextRetrievalIndex(options);
    index.addDocuments(documents);
    return index;
  }

  /** O(1): exposed Part 22 compressed trie mapping each active term to its internal ordinal. */
  get dictionary(): CompressedTrie<number> {
    return this.dictionaryTrie;
  }

  /** O(N): fresh snapshot of the stored documents in insertion order. */
  get documents(): IndexedDocument[] {
    return this.toArray();
  }

  /** O(V log V): fresh lexicographically sorted vocabulary snapshot. */
  get vocabulary(): string[] {
    return this.terms();
  }

  /** O(1): number of active documents. */
  get documentCount(): number {
    return this._size;
  }

  /** O(1): number of active vocabulary terms. */
  get vocabularySize(): number {
    return this.activeTermCount;
  }

  /** O(1): alias for {@link vocabularySize}. */
  get termCount(): number {
    return this.activeTermCount;
  }

  /** O(1): total number of postings across all terms. */
  get postingCount(): number {
    return this.totalPostings;
  }

  /** O(1): total number of analyzed tokens in active documents. */
  get tokenCount(): number {
    return this.totalTokens;
  }

  /** O(1): mean document length in tokens, or 0 for an empty collection. */
  get averageDocumentLength(): number {
    return this._size === 0 ? 0 : this.totalTokens / this._size;
  }

  /** O(1): whether positions are stored. */
  get positional(): boolean {
    return this.config.positions;
  }

  /** O(1): current resolved BM25 saturation parameter. */
  get k1(): number {
    return this.config.k1;
  }

  /** O(1): current resolved BM25 length-normalization parameter. */
  get b(): number {
    return this.config.b;
  }

  /** O(N + P): clears the index and loads a fresh collection. */
  build(documents: Iterable<DocumentInput>): this {
    this.clear();
    return this.addDocuments(documents);
  }

  /**
   * O(P): adds one document. Documents without an `id` get the next free numeric id.
   * Duplicate ids and malformed inputs throw before the index is mutated.
   */
  addDocument(document: DocumentInput): this {
    this.addDocuments([document]);
    return this;
  }

  /** Alias for {@link addDocument}. */
  add(document: DocumentInput): this {
    return this.addDocument(document);
  }

  /** O(P) batch: adds documents, encoding each affected posting list once. */
  addDocuments(documents: Iterable<DocumentInput>): this {
    if (typeof documents === "string" || !hasIterator(documents)) {
      throw new TypeError("documents must be an iterable of document inputs");
    }
    const parsedInputs: Array<{ id: DocId; text: string }> = [];
    const batchIds = new Set<DocId>();
    let index = 0;
    for (const input of documents) {
      const parsed = parseDocumentInput(input, `documents[${index}]`);
      let id = parsed.id;
      if (id === undefined) {
        id = this.nextAutoId;
        while (
          this.internalByDocId.has(id) || batchIds.has(id)
        ) {
          id++;
        }
        this.nextAutoId = (id as number) + 1;
      }
      if (this.internalByDocId.has(id) || batchIds.has(id)) {
        throw new TypeError(`duplicate document id ${JSON.stringify(id)}`);
      }
      batchIds.add(id);
      parsedInputs.push({ id, text: parsed.text });
      index++;
    }
    if (parsedInputs.length === 0) {
      return this;
    }
    const prepared: Array<{
      id: DocId;
      text: string;
      tokens: string[];
    }> = parsedInputs.map((entry) => ({
      id: entry.id,
      text: entry.text,
      tokens: tokenizeResolved(entry.text, this.config.tokenize),
    }));
    const pending = new Map<string, Posting[]>();
    let addedTokens = 0;
    for (const entry of prepared) {
      const internalId = this.nextInternalId++;
      const record: InternalDocument = {
        internalId,
        id: entry.id,
        text: entry.text,
        length: entry.tokens.length,
      };
      this.documentsByInternal.set(internalId, record);
      this.internalByDocId.set(entry.id, internalId);
      this._size++;
      addedTokens += entry.tokens.length;
      if (this.config.positions) {
        const positionsByTerm = new Map<string, number[]>();
        for (let position = 0; position < entry.tokens.length; position++) {
          const term = entry.tokens[position] as string;
          const positions = positionsByTerm.get(term);
          if (positions === undefined) {
            positionsByTerm.set(term, [position]);
          } else {
            positions.push(position);
          }
        }
        for (const [term, positions] of positionsByTerm) {
          let entries = pending.get(term);
          if (entries === undefined) {
            entries = [];
            pending.set(term, entries);
          }
          entries.push({
            doc: internalId,
            frequency: positions.length,
            positions,
          });
        }
      } else {
        const counts = new Map<string, number>();
        for (const term of entry.tokens) {
          counts.set(term, (counts.get(term) ?? 0) + 1);
        }
        for (const [term, frequency] of counts) {
          let entries = pending.get(term);
          if (entries === undefined) {
            entries = [];
            pending.set(term, entries);
          }
          entries.push({ doc: internalId, frequency });
        }
      }
    }
    for (const [term, entries] of pending) {
      let termId = this.dictionaryTrie.get(term);
      const addedCf = entries.reduce(
        (sum, entry) => sum + entry.frequency,
        0,
      );
      const addedMaxTf = entries.reduce(
        (maximum, entry) => Math.max(maximum, entry.frequency),
        0,
      );
      if (termId === undefined) {
        const list = PostingList.fromEntries(entries, {
          positions: this.config.positions,
          blockSize: this.config.postingBlockSize,
        });
        termId = this.termRecords.length;
        this.termRecords.push({
          term,
          list,
          cf: addedCf,
          maxTf: addedMaxTf,
          active: true,
        });
        this.dictionaryTrie.set(term, termId);
        this.activeTermCount++;
      } else {
        const existing = this.termRecords[termId] as TermRecord;
        const combined = [...existing.list.toArray(), ...entries];
        const list = PostingList.fromEntries(combined, {
          positions: this.config.positions,
          blockSize: this.config.postingBlockSize,
        });
        this.termRecords[termId] = {
          term,
          list,
          cf: existing.cf + addedCf,
          maxTf: Math.max(existing.maxTf, addedMaxTf),
          active: true,
        };
      }
      this.totalPostings += entries.length;
    }
    this.totalTokens += addedTokens;
    this.completionCache = null;
    this.suggestCache = null;
    this.touch();
    return this;
  }

  /** Alias for {@link addDocument}. */
  insertDocument(document: DocumentInput): this {
    return this.addDocument(document);
  }

  /** Alias for {@link addDocuments}. */
  addAll(documents: Iterable<DocumentInput>): this {
    return this.addDocuments(documents);
  }

  /** O(P_term) per affected term: removes a document and returns whether it existed. */
  removeDocument(id: DocId): boolean {
    const internalId = this.internalByDocId.get(id);
    if (internalId === undefined) {
      return false;
    }
    const document = this.documentsByInternal.get(internalId) as InternalDocument;
    const tokens = tokenizeResolved(document.text, this.config.tokenize);
    const counts = new Map<string, number>();
    for (const token of tokens) {
      counts.set(token, (counts.get(token) ?? 0) + 1);
    }
    this.totalPostings -= counts.size;
    for (const term of counts.keys()) {
      const termId = this.dictionaryTrie.get(term);
      if (termId === undefined) {
        continue;
      }
      const existing = this.termRecords[termId] as TermRecord;
      const list = existing.list.withoutDoc(internalId);
      if (list.length === 0) {
        this.termRecords[termId] = {
          term,
          list,
          cf: 0,
          maxTf: 0,
          active: false,
        };
        this.dictionaryTrie.delete(term);
        this.activeTermCount--;
      } else {
        let cf = 0;
        let maxTf = 0;
        for (const posting of list) {
          cf += posting.frequency;
          if (posting.frequency > maxTf) {
            maxTf = posting.frequency;
          }
        }
        this.termRecords[termId] = {
          term,
          list,
          cf,
          maxTf,
          active: true,
        };
      }
    }
    this.totalTokens -= document.length;
    this.documentsByInternal.delete(internalId);
    this.internalByDocId.delete(id);
    this._size--;
    this.completionCache = null;
    this.suggestCache = null;
    this.touch();
    return true;
  }

  /** Alias for {@link removeDocument}. */
  deleteDocument(id: DocId): boolean {
    return this.removeDocument(id);
  }

  /** Alias for {@link removeDocument}. */
  delete(id: DocId): boolean {
    return this.removeDocument(id);
  }

  /** O(1): the stored document for an external id, or `undefined`. */
  getDocument(id: DocId): IndexedDocument | undefined {
    const internalId = this.internalByDocId.get(id);
    if (internalId === undefined) {
      return undefined;
    }
    const record = this.documentsByInternal.get(internalId) as InternalDocument;
    return { id: record.id, text: record.text, length: record.length };
  }

  /** Alias for {@link getDocument}. */
  document(id: DocId): IndexedDocument | undefined {
    return this.getDocument(id);
  }

  /** O(1): whether a document id is present. */
  hasDocument(id: DocId): boolean {
    return this.internalByDocId.has(id);
  }

  /** O(N): active external document ids in insertion order. */
  documentIds(): DocId[] {
    const ids: DocId[] = [];
    for (const record of this.documentsByInternal.values()) {
      ids.push(record.id);
    }
    return ids;
  }

  /** O(N): active documents in insertion order. */
  override toArray(): IndexedDocument[] {
    const documents: IndexedDocument[] = [];
    for (const record of this.documentsByInternal.values()) {
      documents.push({
        id: record.id,
        text: record.text,
        length: record.length,
      });
    }
    return documents;
  }

  override [Symbol.iterator](): IterableIterator<IndexedDocument> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(N + P): discards every document and derived structure. */
  override clear(): void {
    this.documentsByInternal.clear();
    this.internalByDocId.clear();
    this.nextInternalId = 0;
    this.nextAutoId = 0;
    this.dictionaryTrie.clear();
    this.termRecords.length = 0;
    this.activeTermCount = 0;
    this.totalTokens = 0;
    this.totalPostings = 0;
    this.completionCache = null;
    this.suggestCache = null;
    this._size = 0;
    this.touch();
  }

  /** O(V): active vocabulary terms, sorted lexicographically, under an optional prefix. */
  terms(prefix = ""): string[] {
    if (typeof prefix !== "string") {
      throw new TypeError("prefix must be a string");
    }
    const normalized = foldTerm(prefix, this.config.tokenize.caseSensitive);
    return [...this.dictionaryTrie.keys(normalized)];
  }

  /** O(length): whether an analyzed term exists in the vocabulary. */
  hasTerm(term: string): boolean {
    return this.lookupTerm(term) !== undefined;
  }

  /** O(length): statistics for one term, or `undefined`. */
  termStats(term: string): TermStats | undefined {
    const record = this.lookupTerm(term);
    if (record === undefined) {
      return undefined;
    }
    return {
      term: record.term,
      df: record.list.length,
      cf: record.cf,
      maxTf: record.maxTf,
    };
  }

  /** O(P): statistics for every active term in insertion order. */
  allTermStats(): TermStats[] {
    const stats: TermStats[] = [];
    for (const record of this.termRecords) {
      if (record.active) {
        stats.push({
          term: record.term,
          df: record.list.length,
          cf: record.cf,
          maxTf: record.maxTf,
        });
      }
    }
    return stats;
  }

  /** O(length): the compressed posting list for a term, or `undefined`. */
  postingList(term: string): PostingList | undefined {
    return this.lookupTerm(term)?.list;
  }

  /** O(df): decoded postings for a term. */
  postings(term: string): Posting[] {
    return this.postingList(term)?.toArray() ?? [];
  }

  /**
   * O(affected postings): ranks documents for the query. `"or"` mode returns any-document matches
   * ranked by BM25; `"and"` mode requires every query term. Result ties break by internal document
   * order (insertion order).
   */
  search(query: string, options?: SearchOptions): SearchResult[] {
    if (typeof query !== "string") {
      throw new TypeError("query must be a string");
    }
    const resolved = resolveSearchOptions(options, this.config);
    if (resolved.topK === 0) {
      return [];
    }
    const tokens = tokenizeResolved(query, this.config.tokenize);
    if (tokens.length === 0) {
      return [];
    }
    const queryWeights = new Map<string, number>();
    for (const token of tokens) {
      queryWeights.set(token, (queryWeights.get(token) ?? 0) + 1);
    }
    const cursors: TermCursor[] = [];
    for (const [term, weight] of queryWeights) {
      const record = this.lookupExactTerm(term);
      if (record === undefined) {
        if (resolved.mode === "and") {
          return [];
        }
        continue;
      }
      const idf = bm25Idf(record.list.length, this._size);
      const maxScore = idf * (resolved.k1 + 1) * weight;
      cursors.push(
        new TermCursor(term, record.list, idf, weight, maxScore),
      );
    }
    if (cursors.length === 0) {
      return [];
    }
    const avgDocLength = this.averageDocumentLength;
    const docLength: DocLengthLookup = (doc) =>
      (this.documentsByInternal.get(doc) as InternalDocument).length;
    let scored: InternalScored[];
    if (resolved.mode === "and") {
      scored = searchConjunctive(
        cursors,
        resolved.topK,
        resolved.minScore,
        avgDocLength,
        resolved.k1,
        resolved.b,
        docLength,
      );
    } else if (resolved.algorithm === "wand") {
      scored = searchWand(
        cursors,
        resolved.topK,
        resolved.minScore,
        avgDocLength,
        resolved.k1,
        resolved.b,
        docLength,
      );
    } else if (resolved.algorithm === "maxscore") {
      scored = searchMaxScore(
        cursors,
        resolved.topK,
        resolved.minScore,
        avgDocLength,
        resolved.k1,
        resolved.b,
        docLength,
      );
    } else {
      scored = searchExhaustive(
        cursors,
        resolved.topK,
        resolved.minScore,
        avgDocLength,
        resolved.k1,
        resolved.b,
        docLength,
      );
    }
    return scored.map((entry) => ({
      doc: (this.documentsByInternal.get(entry.doc) as InternalDocument).id,
      score: entry.score,
    }));
  }

  /** Alias for {@link search}. */
  query(query: string, options?: SearchOptions): SearchResult[] {
    return this.search(query, options);
  }

  /** O(P): documents containing every query term, in document order. */
  conjunctive(query: string): DocId[] {
    if (typeof query !== "string") {
      throw new TypeError("query must be a string");
    }
    const tokens = tokenizeResolved(query, this.config.tokenize);
    const uniqueTerms = [...new Set(tokens)];
    if (uniqueTerms.length === 0) {
      return [];
    }
    const cursors: PostingCursor[] = [];
    for (const term of uniqueTerms) {
      const record = this.lookupExactTerm(term);
      if (record === undefined) {
        return [];
      }
      cursors.push(new PostingCursor(term, record.list));
    }
    const results: DocId[] = [];
    while (true) {
      let maxDoc = -1;
      let exhausted = false;
      for (const cursor of cursors) {
        const doc = cursor.doc();
        if (doc === undefined) {
          exhausted = true;
          break;
        }
        if (doc > maxDoc) {
          maxDoc = doc;
        }
      }
      if (exhausted) {
        break;
      }
      let allEqual = true;
      for (const cursor of cursors) {
        if ((cursor.doc() as number) < maxDoc) {
          cursor.seek(maxDoc);
          allEqual = false;
        }
      }
      if (allEqual) {
        results.push(
          (this.documentsByInternal.get(maxDoc) as InternalDocument).id,
        );
        for (const cursor of cursors) {
          cursor.next();
        }
      }
    }
    return results;
  }

  /** Alias for {@link conjunctive}. */
  intersect(query: string): DocId[] {
    return this.conjunctive(query);
  }

  /** Alias for {@link phrase}. */
  phraseSearch(query: string, options?: PhraseOptions | number): DocId[] {
    return this.phrase(query, options);
  }

  /**
   * O(shortest postings · log longest): documents containing the phrase in adjacent token
   * positions. Quotes around the query are optional and stripped when balanced. Requires
   * `positions: true`. Returns document ids in document order.
   */
  phrase(query: string, options: PhraseOptions | number = {}): DocId[] {
    if (typeof query !== "string") {
      throw new TypeError("query must be a string");
    }
    if (!this.config.positions) {
      throw new UnsupportedError("phrase queries require positions: true");
    }
    let topK = Infinity;
    if (typeof options === "number") {
      topK = options;
    } else {
      if (
        options === null || typeof options !== "object" ||
        Array.isArray(options)
      ) {
        throw new TypeError("phrase options must be an object or a number");
      }
      topK = options.topK ?? Infinity;
    }
    if (
      typeof topK !== "number" ||
      (topK !== Infinity && (!Number.isInteger(topK) || topK < 0))
    ) {
      throw new RangeError("topK must be a non-negative integer or Infinity");
    }
    if (topK === 0) {
      return [];
    }
    let text = query.trim();
    if (
      text.length >= 2 &&
      ((text.startsWith('"') && text.endsWith('"')) ||
        (text.startsWith("'") && text.endsWith("'")))
    ) {
      text = text.slice(1, -1);
    }
    const tokens = tokenizeResolved(text, this.config.tokenize);
    if (tokens.length === 0) {
      return [];
    }
    const uniqueTerms = [...new Set(tokens)];
    const cursors: PostingCursor[] = [];
    for (const term of uniqueTerms) {
      const record = this.lookupExactTerm(term);
      if (record === undefined) {
        return [];
      }
      cursors.push(new PostingCursor(term, record.list));
    }
    const results: DocId[] = [];
    while (true) {
      let maxDoc = -1;
      let exhausted = false;
      for (const cursor of cursors) {
        const doc = cursor.doc();
        if (doc === undefined) {
          exhausted = true;
          break;
        }
        if (doc > maxDoc) {
          maxDoc = doc;
        }
      }
      if (exhausted) {
        break;
      }
      let allEqual = true;
      for (const cursor of cursors) {
        if ((cursor.doc() as number) < maxDoc) {
          cursor.seek(maxDoc);
          allEqual = false;
        }
      }
      if (allEqual) {
        const positionsByTerm = new Map<string, number[]>();
        for (const cursor of cursors) {
          positionsByTerm.set(cursor.term, cursor.positions());
        }
        const positionLists = tokens.map((token) =>
          positionsByTerm.get(token) as number[]
        );
        if (matchesPhrase(positionLists)) {
          results.push(
            (this.documentsByInternal.get(maxDoc) as InternalDocument).id,
          );
          if (results.length >= topK) {
            break;
          }
        }
        for (const cursor of cursors) {
          cursor.next();
        }
      }
    }
    return results;
  }

  /**
   * O(prefix length + visited trie nodes · log heap): top vocabulary completions ranked by
   * collection frequency, ties lexicographic.
   */
  complete(prefix: string, limitOrOptions: number | CompleteOptions = 10): string[] {
    return this.completeWithStats(prefix, limitOrOptions).map((entry) =>
      entry.term
    );
  }

  /** Like {@link complete} but returns popularity and document-frequency statistics. */
  completeWithStats(
    prefix: string,
    limitOrOptions: number | CompleteOptions = 10,
  ): CompletionSuggestion[] {
    if (typeof prefix !== "string") {
      throw new TypeError("prefix must be a string");
    }
    let limit = 10;
    if (typeof limitOrOptions === "number") {
      limit = limitOrOptions;
    } else {
      if (
        limitOrOptions === null || typeof limitOrOptions !== "object" ||
        Array.isArray(limitOrOptions)
      ) {
        throw new TypeError("complete options must be an object or a limit");
      }
      limit = limitOrOptions.limit ?? 10;
    }
    if (!Number.isInteger(limit) || limit < 0) {
      throw new RangeError("limit must be a non-negative integer");
    }
    if (limit === 0) {
      return [];
    }
    const normalized = foldTerm(prefix, this.config.tokenize.caseSensitive);
    if (this.completionCache === null) {
      const trie = new CompletionTrie();
      for (const record of this.termRecords) {
        if (record.active) {
          trie.insert(record.term, record.cf, record.list.length);
        }
      }
      this.completionCache = trie;
    }
    return this.completionCache.complete(normalized, limit);
  }

  /** Alias for {@link complete}. */
  autocomplete(prefix: string, limitOrOptions: number | CompleteOptions = 10): string[] {
    return this.complete(prefix, limitOrOptions);
  }

  /** O(E · edit distance): spelling suggestions within a small Levenshtein distance. */
  suggest(
    term: string,
    options?: SuggestOptions | number,
  ): string[] {
    return this.suggestDetailed(term, options).map((entry) => entry.term);
  }

  /** Like {@link suggest} but returns distance, popularity, and document frequency. */
  suggestDetailed(
    term: string,
    options?: SuggestOptions | number,
  ): EditSuggestion[] {
    if (typeof term !== "string") {
      throw new TypeError("term must be a string");
    }
    const resolved = resolveSuggestOptions(options);
    if (resolved.limit === 0) {
      return [];
    }
    const query = foldTerm(term.trim(), this.config.tokenize.caseSensitive);
    if (query.length === 0) {
      return [];
    }
    if (this.activeTermCount === 0) {
      return [];
    }
    let method = resolved.method;
    if (method === "auto") {
      method = this.activeTermCount > 4096 ? "shift-or" : "metric";
    }
    const results: EditSuggestion[] = [];
    if (method === "metric") {
      const queryLength = Array.from(query).length;
      if (
        this.suggestCache === null ||
        this.suggestCache.dimensions < queryLength + 1
      ) {
        const active = this.termRecords.filter((record) => record.active);
        let maxLength = queryLength;
        for (const record of active) {
          const length = Array.from(record.term).length;
          if (length > maxLength) {
            maxLength = length;
          }
        }
        const dimensions = maxLength + 1;
        const tree = new MetricTree<string>({
          dimensions,
          metric: vectorLevenshtein,
        });
        const entries: Array<readonly [number[], string]> = [];
        for (const record of active) {
          entries.push([
            encodeWordVector(record.term, dimensions),
            record.term,
          ]);
        }
        tree.build(entries);
        this.suggestCache = { tree, dimensions };
      }
      const tree = this.suggestCache.tree;
      const queryVector = encodeWordVector(query, this.suggestCache.dimensions);
      const matches = tree.range(queryVector, resolved.maxDistance);
      for (const match of matches) {
        const record = this.lookupExactTerm(match.value);
        if (record === undefined) {
          continue;
        }
        results.push({
          term: record.term,
          distance: match.distance,
          popularity: record.cf,
          df: record.list.length,
        });
      }
    } else {
      const matcher = new ShiftOr(query, { caseSensitive: true });
      for (const record of this.termRecords) {
        if (!record.active) {
          continue;
        }
        if (
          Math.abs(record.term.length - query.length) > resolved.maxDistance
        ) {
          continue;
        }
        if (matcher.approximate(record.term, resolved.maxDistance).length === 0) {
          continue;
        }
        const distance = levenshtein(query, record.term);
        if (distance <= resolved.maxDistance) {
          results.push({
            term: record.term,
            distance,
            popularity: record.cf,
            df: record.list.length,
          });
        }
      }
    }
    results.sort((left, right) =>
      left.distance - right.distance ||
      right.popularity - left.popularity ||
      (left.term < right.term ? -1 : left.term > right.term ? 1 : 0)
    );
    return results.slice(0, resolved.limit);
  }

  /** O(N · shingles + candidate pairs): near-duplicate document pairs surviving the threshold. */
  nearDuplicatePairs(options?: NearDuplicateOptions): NearDuplicatePair[] {
    const resolved = resolveNearDuplicateOptions(options, this.config.seed);
    const signatureLength = resolved.bands * resolved.rows;
    const lsh = new MinHashLSH<number>({
      bands: resolved.bands,
      rows: resolved.rows,
    });
    const records = new Map<number, ShingleDocument>();
    for (const document of this.documentsByInternal.values()) {
      const tokens = tokenizeResolved(document.text, this.config.tokenize);
      const shingleValues = shingles(tokens, resolved.shingle);
      const signature = minhashSignature(
        shingleValues,
        signatureLength,
        resolved.seed,
      );
      const record: ShingleDocument = {
        internalId: document.internalId,
        externalId: document.id,
        shingleSet: new Set(shingleValues),
        signature,
      };
      records.set(document.internalId, record);
      if (shingleValues.length > 0) {
        lsh.insert(document.internalId, signature);
      }
    }
    const candidatePairs = new Map<string, readonly [number, number]>();
    for (const [leftId, rightId] of lsh.candidatePairs()) {
      const low = Math.min(leftId, rightId);
      const high = Math.max(leftId, rightId);
      candidatePairs.set(`${low}:${high}`, [low, high]);
    }
    if (records.size <= 128) {
      const internalIds = [...records.keys()];
      for (let i = 0; i < internalIds.length; i++) {
        const leftId = internalIds[i] as number;
        const left = records.get(leftId) as ShingleDocument;
        if (left.shingleSet.size === 0) {
          continue;
        }
        for (let j = i + 1; j < internalIds.length; j++) {
          const rightId = internalIds[j] as number;
          const right = records.get(rightId) as ShingleDocument;
          if (right.shingleSet.size === 0) {
            continue;
          }
          const low = Math.min(leftId, rightId);
          const high = Math.max(leftId, rightId);
          candidatePairs.set(`${low}:${high}`, [low, high]);
        }
      }
    }
    const pairs: NearDuplicatePair[] = [];
    const orderedPairs = [...candidatePairs.values()].sort((left, right) =>
      left[0] - right[0] || left[1] - right[1]
    );
    for (const [leftId, rightId] of orderedPairs) {
      const left = records.get(leftId) as ShingleDocument;
      const right = records.get(rightId) as ShingleDocument;
      const estimated = minhashSimilarity(left.signature, right.signature);
      const exact = jaccardSimilarity(left.shingleSet, right.shingleSet);
      const similarity = resolved.verify ? exact : estimated;
      if (similarity >= resolved.threshold) {
        pairs.push({
          a: left.externalId,
          b: right.externalId,
          estimatedSimilarity: estimated,
          jaccard: exact,
        });
      }
    }
    return pairs;
  }

  /** O(N · shingles + candidate pairs): connected clusters of similar documents. */
  nearDuplicates(options?: NearDuplicateOptions): DocId[][] {
    const resolved = resolveNearDuplicateOptions(options, this.config.seed);
    const pairs = this.nearDuplicatePairs(options);
    const documents = [...this.documentsByInternal.values()];
    const indexByInternal = new Map<number, number>();
    for (let index = 0; index < documents.length; index++) {
      indexByInternal.set(
        (documents[index] as InternalDocument).internalId,
        index,
      );
    }
    const parent = new Array<number>(documents.length);
    const rank = new Array<number>(documents.length).fill(0);
    for (let index = 0; index < parent.length; index++) {
      parent[index] = index;
    }
    const find = (value: number): number => {
      let root = value;
      while ((parent[root] as number) !== root) {
        root = parent[root] as number;
      }
      let current = value;
      while (current !== root) {
        const next = parent[current] as number;
        parent[current] = root;
        current = next;
      }
      return root;
    };
    const union = (left: number, right: number): void => {
      let leftRoot = find(left);
      let rightRoot = find(right);
      if (leftRoot === rightRoot) {
        return;
      }
      if ((rank[leftRoot] as number) < (rank[rightRoot] as number)) {
        const swap = leftRoot;
        leftRoot = rightRoot;
        rightRoot = swap;
      }
      parent[rightRoot] = leftRoot;
      if (
        (rank[leftRoot] as number) === (rank[rightRoot] as number)
      ) {
        rank[leftRoot] = (rank[leftRoot] as number) + 1;
      }
    };
    for (const pair of pairs) {
      const leftIndex = indexByInternal.get(
        this.internalByDocId.get(pair.a) as number,
      );
      const rightIndex = indexByInternal.get(
        this.internalByDocId.get(pair.b) as number,
      );
      if (leftIndex !== undefined && rightIndex !== undefined) {
        union(leftIndex, rightIndex);
      }
    }
    const groups = new Map<number, DocId[]>();
    for (let index = 0; index < documents.length; index++) {
      const root = find(index);
      let group = groups.get(root);
      if (group === undefined) {
        group = [];
        groups.set(root, group);
      }
      group.push((documents[index] as InternalDocument).id);
    }
    const clusters: DocId[][] = [];
    for (const group of groups.values()) {
      if (group.length >= 2 || resolved.includeSingletons) {
        clusters.push(group);
      }
    }
    return clusters;
  }

  /** Alias for {@link stats}. */
  indexStats(): IndexStats {
    return this.stats();
  }

  /** O(1): encoded bits per posting across the active vocabulary. */
  bitsPerPosting(): number {
    if (this.totalPostings === 0) {
      return 0;
    }
    let bits = 0;
    for (const record of this.termRecords) {
      if (record.active) {
        bits += record.list.bitSize;
      }
    }
    return bits / this.totalPostings;
  }

  /** O(N + V): collection, vocabulary, and encoding statistics. */
  stats(): IndexStats {
    let minDocumentLength = Infinity;
    let maxDocumentLength = 0;
    for (const document of this.documentsByInternal.values()) {
      if (document.length < minDocumentLength) {
        minDocumentLength = document.length;
      }
      if (document.length > maxDocumentLength) {
        maxDocumentLength = document.length;
      }
    }
    let encodedBits = 0;
    let postingBlockCount = 0;
    for (const record of this.termRecords) {
      if (record.active) {
        encodedBits += record.list.bitSize;
        postingBlockCount += record.list.blockCount;
      }
    }
    return {
      documentCount: this._size,
      termCount: this.activeTermCount,
      postingCount: this.totalPostings,
      tokenCount: this.totalTokens,
      totalTermFrequency: this.totalTokens,
      averageDocumentLength: this.averageDocumentLength,
      minDocumentLength: this._size === 0 ? 0 : minDocumentLength,
      maxDocumentLength,
      encodedBits,
      bitsPerPosting: this.totalPostings === 0
        ? 0
        : encodedBits / this.totalPostings,
      postingBlockCount,
      postingBlockSize: this.config.postingBlockSize,
    };
  }

  /** O(N + V + P): verifies document maps, dictionary entries, postings, and live caches. */
  override validate(): true | string {
    if (
      this._size !== this.documentsByInternal.size ||
      this._size !== this.internalByDocId.size
    ) {
      return "document count does not match the stored maps";
    }
    let previousInternal = -1;
    let totalTokens = 0;
    for (const [internalId, document] of this.documentsByInternal) {
      if (internalId !== document.internalId) {
        return "document map key does not match its internal id";
      }
      if (internalId <= previousInternal) {
        return "documents are not in increasing internal id order";
      }
      previousInternal = internalId;
      try {
        validateDocId(document.id, "document id");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid document id";
      }
      if (typeof document.text !== "string") {
        return "document text is not a string";
      }
      if (!Number.isInteger(document.length) || document.length < 0) {
        return "document length is invalid";
      }
      if (this.internalByDocId.get(document.id) !== internalId) {
        return `document ${JSON.stringify(document.id)} is not indexed by id`;
      }
      totalTokens += document.length;
    }
    if (previousInternal >= this.nextInternalId) {
      return "document internal id is not below the next id";
    }
    const trieStatus = this.dictionaryTrie.validate();
    if (trieStatus !== true) {
      return `dictionary: ${trieStatus}`;
    }
    let activeTerms = 0;
    let totalPostings = 0;
    for (let termId = 0; termId < this.termRecords.length; termId++) {
      const record = this.termRecords[termId] as TermRecord;
      if (!record.active) {
        if (record.list.length !== 0 || record.cf !== 0 || record.maxTf !== 0) {
          return `inactive term ${JSON.stringify(record.term)} has stale statistics`;
        }
        if (this.dictionaryTrie.get(record.term) === termId) {
          return `inactive term ${JSON.stringify(record.term)} is still in the dictionary`;
        }
        continue;
      }
      activeTerms++;
      if (this.dictionaryTrie.get(record.term) !== termId) {
        return `term ${JSON.stringify(record.term)} is not mapped to its record`;
      }
      const listStatus = record.list.validate();
      if (listStatus !== true) {
        return `term ${JSON.stringify(record.term)} postings: ${listStatus}`;
      }
      if (record.list.length !== 0 && !this.config.positions && record.list.positional) {
        return `term ${JSON.stringify(record.term)} unexpectedly stores positions`;
      }
      let cf = 0;
      let maxTf = 0;
      for (const posting of record.list) {
        const document = this.documentsByInternal.get(posting.doc);
        if (document === undefined) {
          return `term ${JSON.stringify(record.term)} posts to a missing document`;
        }
        cf += posting.frequency;
        if (posting.frequency > maxTf) {
          maxTf = posting.frequency;
        }
        if (posting.frequency > document.length) {
          return `term ${JSON.stringify(record.term)} frequency exceeds document length`;
        }
        if (posting.positions !== undefined) {
          const last = posting.positions[posting.positions.length - 1] as number;
          if (last >= document.length) {
            return `term ${JSON.stringify(record.term)} position exceeds document length`;
          }
        }
      }
      if (cf !== record.cf) {
        return `term ${JSON.stringify(record.term)} collection frequency is stale`;
      }
      if (maxTf !== record.maxTf) {
        return `term ${JSON.stringify(record.term)} maximum frequency is stale`;
      }
      totalPostings += record.list.length;
    }
    if (activeTerms !== this.activeTermCount) {
      return "active term count is stale";
    }
    if (this.dictionaryTrie.size !== activeTerms) {
      return "dictionary size does not match active terms";
    }
    if (totalPostings !== this.totalPostings) {
      return "posting count is stale";
    }
    if (totalTokens !== this.totalTokens) {
      return "token count is stale";
    }
    if (this.completionCache !== null) {
      const status = this.completionCache.validate();
      if (status !== true) {
        return `completion cache: ${status}`;
      }
      if (this.completionCache.size !== activeTerms) {
        return "completion cache size is stale";
      }
    }
    if (this.suggestCache !== null) {
      const status = this.suggestCache.tree.validate();
      if (status !== true) {
        return `suggestion cache: ${status}`;
      }
      if (this.suggestCache.tree.size !== activeTerms) {
        return "suggestion cache size is stale";
      }
    }
    return true;
  }

  /** O(N): serializes options and documents; custom tokenizer functions cannot be serialized. */
  serialize(): string {
    if (this.config.tokenize.tokenizer !== undefined) {
      throw new UnsupportedError("custom tokenizers cannot be serialized");
    }
    return serializeRecord("TextRetrievalIndex", {
      options: {
        caseSensitive: this.config.tokenize.caseSensitive,
        positions: this.config.positions,
        stopWords: [...this.config.tokenize.stopWords],
        minTokenLength: this.config.tokenize.minTokenLength,
        maxTokenLength: this.config.tokenize.maxTokenLength === Infinity
          ? null
          : this.config.tokenize.maxTokenLength,
        postingBlockSize: this.config.postingBlockSize,
        k1: this.config.k1,
        b: this.config.b,
        seed: this.config.seed,
      },
      documents: [...this.documentsByInternal.values()].map((document) => ({
        id: document.id,
        text: document.text,
      })),
    });
  }

  /** O(N + P): rebuilds and validates an index from its serialized form. */
  static deserialize(
    json: unknown,
    options?: TextRetrievalOptions,
  ): TextRetrievalIndex {
    const record = parseSerialized(json, "TextRetrievalIndex");
    const optionsRecord = readObject(record.options, "options");
    const stopWordsRaw = readArray(optionsRecord, "stopWords");
    const stopWords: string[] = [];
    for (let index = 0; index < stopWordsRaw.length; index++) {
      const word = stopWordsRaw[index];
      if (typeof word !== "string") {
        throw new TypeError(`stopWords[${index}] must be a string`);
      }
      stopWords.push(word);
    }
    const maxRaw = optionsRecord.maxTokenLength;
    let maxTokenLength: number;
    if (maxRaw === null) {
      maxTokenLength = Infinity;
    } else if (typeof maxRaw === "number" && Number.isInteger(maxRaw)) {
      maxTokenLength = maxRaw;
    } else {
      throw new TypeError("maxTokenLength must be an integer or null");
    }
    const serializedOptions: TextRetrievalOptions = {
      caseSensitive: readBoolean(optionsRecord, "caseSensitive"),
      positions: readBoolean(optionsRecord, "positions"),
      stopWords,
      minTokenLength: readInteger(optionsRecord, "minTokenLength"),
      maxTokenLength,
      postingBlockSize: readInteger(optionsRecord, "postingBlockSize"),
      k1: readNumber(optionsRecord, "k1"),
      b: readNumber(optionsRecord, "b"),
      seed: readNumber(optionsRecord, "seed"),
    };
    const mergedOptions = mergeDefinedOptions(serializedOptions, options);
    const rawDocuments = readArray(record, "documents");
    const documents: Array<{ id: DocId; text: string }> = [];
    for (let index = 0; index < rawDocuments.length; index++) {
      const item = readObject(rawDocuments[index], `documents[${index}]`);
      documents.push({
        id: validateDocId(item.id, `documents[${index}].id`),
        text: readString(item, "text"),
      });
    }
    const index = new TextRetrievalIndex(mergedOptions);
    index.addDocuments(documents);
    const status = index.validate();
    if (status !== true) {
      throw new TypeError(`Invalid TextRetrievalIndex payload: ${status}`);
    }
    return index;
  }

  private lookupTerm(term: string): TermRecord | undefined {
    if (typeof term !== "string") {
      throw new TypeError("term must be a string");
    }
    const normalized = foldTerm(
      term.trim(),
      this.config.tokenize.caseSensitive,
    );
    return this.lookupExactTerm(normalized);
  }

  private lookupExactTerm(term: string): TermRecord | undefined {
    const termId = this.dictionaryTrie.get(term);
    if (termId === undefined) {
      return undefined;
    }
    const record = this.termRecords[termId];
    if (record === undefined || !record.active) {
      return undefined;
    }
    return record;
  }
}

export { TextRetrievalIndex as Index };
export { TextRetrievalIndex as InvertedIndex };
export { TextRetrievalIndex as SearchIndex };
export { TextRetrievalIndex as TextRetrievalSolver };
export { TextRetrievalIndex as RetrievalSolver };
