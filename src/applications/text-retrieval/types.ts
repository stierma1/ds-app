/** External document identifier. Numeric ids are dense-friendly; strings are arbitrary keys. */
export type DocId = string | number;

/** Document accepted when building or extending an index. Strings get an auto-assigned numeric id. */
export type DocumentInput =
  | string
  | {
    readonly id?: DocId;
    readonly text: string;
  };

/** One document stored in the index, in insertion order. */
export interface IndexedDocument {
  readonly id: DocId;
  readonly text: string;
  /** Number of analyzed tokens. */
  readonly length: number;
}

/** Options for tokenization shared by the index and standalone tokenizer. */
export interface TokenizeOptions {
  /** Keep token case; defaults to `false` (case-folded tokens). */
  caseSensitive?: boolean;
  /** Custom tokenizer producing raw token strings; defaults to Unicode word tokens. */
  tokenizer?: (text: string) => Iterable<string>;
  /** Words discarded after case folding; defaults to none. */
  stopWords?: Iterable<string> | false;
  /** Minimum token code-point length kept; defaults to 1. */
  minTokenLength?: number;
  /** Maximum token code-point length kept; defaults to `Infinity`. */
  maxTokenLength?: number;
}

/** Construction options for {@link TextRetrievalIndex}. */
export interface TextRetrievalOptions extends TokenizeOptions {
  /** Store token positions for phrase queries; defaults to `true`. */
  positions?: boolean;
  /** Documents per encoded posting block; defaults to 128. */
  postingBlockSize?: number;
  /** Default BM25 term-frequency saturation; defaults to 1.2. */
  k1?: number;
  /** Default BM25 length-normalization weight in `[0, 1]`; defaults to 0.75. */
  b?: number;
  /** Default seed for minhash hash functions; defaults to `0x51ed270b`. */
  seed?: number;
}

/** One posting entry: a document, its term frequency, and optionally sorted token positions. */
export interface Posting {
  /** Internal dense document id. */
  readonly doc: number;
  readonly frequency: number;
  readonly positions?: readonly number[];
}

/** Options for {@link PostingList}. */
export interface PostingListOptions {
  /** Whether positions are stored; defaults to whether entries carry positions. */
  positions?: boolean;
  /** Documents per Elias-Fano block; defaults to 128. */
  blockSize?: number;
}

/** Dictionary statistics for one vocabulary term. */
export interface TermStats {
  readonly term: string;
  /** Number of documents containing the term. */
  readonly df: number;
  /** Total occurrences across the collection. */
  readonly cf: number;
  /** Largest per-document frequency. */
  readonly maxTf: number;
}

/** Ranking mode for {@link TextRetrievalIndex.search}. */
export type SearchMode = "or" | "and";

/** Top-k disjunctive algorithm. */
export type SearchAlgorithm = "wand" | "maxscore" | "exhaustive";

/** Options for ranked search. */
export interface SearchOptions {
  /** Number of results to return; defaults to 10. May be `Infinity`. */
  topK?: number;
  /** `"or"` ranks any-document matches; `"and"` requires every query term. Default `"or"`. */
  mode?: SearchMode;
  /** Disjunctive top-k algorithm; defaults to `"wand"`. */
  algorithm?: SearchAlgorithm;
  /** BM25 term-frequency saturation override; defaults to the index option. */
  k1?: number;
  /** BM25 length-normalization override in `[0, 1]`; defaults to the index option. */
  b?: number;
  /** Drop results scoring below this value; defaults to no threshold. */
  minScore?: number;
}

/** One ranked search result. */
export interface SearchResult {
  readonly doc: DocId;
  readonly score: number;
}

/** Options for phrase search. */
export interface PhraseOptions {
  /** Limit returned documents; defaults to all matches. */
  topK?: number;
}

/** Options for autocomplete. */
export interface CompleteOptions {
  /** Maximum completions returned; defaults to 10. */
  limit?: number;
}

/** One completion entry with popularity statistics. */
export interface CompletionSuggestion {
  readonly term: string;
  /** Collection frequency: total occurrences across all documents. */
  readonly popularity: number;
  readonly df: number;
}

/** Approximate spelling-search strategy. */
export type SuggestMethod = "metric" | "shift-or" | "auto";

/** Options for spelling correction. */
export interface SuggestOptions {
  /** Maximum Levenshtein distance; defaults to 2. */
  maxDistance?: number;
  /** Maximum suggestions returned; defaults to 10. */
  limit?: number;
  /** Search strategy; defaults to `"metric"`. `"auto"` uses Shift-Or above 4096 terms. */
  method?: SuggestMethod;
}

/** One spelling suggestion. */
export interface EditSuggestion {
  readonly term: string;
  readonly distance: number;
  readonly popularity: number;
  readonly df: number;
}

/** Options for near-duplicate detection. */
export interface NearDuplicateOptions {
  /** Word shingle width; defaults to 5. */
  shingle?: number;
  /** Alias for {@link shingle}. */
  shingleSize?: number;
  /** LSH band count; defaults to 20. */
  bands?: number;
  /** Signature rows per band; defaults to 5. */
  rows?: number;
  /** Total hash functions; when `rows` is omitted, rows is `floor(hashes / bands)`. */
  hashes?: number;
  /** Minimum similarity to link documents in `[0, 1]`; defaults to 0.5. */
  threshold?: number;
  /** Seed for the minhash hash family; defaults to the index seed. */
  seed?: number;
  /** Verify candidate pairs with exact Jaccard similarity; defaults to `true`. */
  verify?: boolean;
  /** Include isolated documents as singleton clusters; defaults to `false`. */
  includeSingletons?: boolean;
}

/** One accepted near-duplicate pair. */
export interface NearDuplicatePair {
  readonly a: DocId;
  readonly b: DocId;
  readonly estimatedSimilarity: number;
  readonly jaccard: number;
}

/** Index size and collection statistics. */
export interface IndexStats {
  readonly documentCount: number;
  readonly termCount: number;
  readonly postingCount: number;
  readonly tokenCount: number;
  readonly totalTermFrequency: number;
  readonly averageDocumentLength: number;
  readonly minDocumentLength: number;
  readonly maxDocumentLength: number;
  readonly encodedBits: number;
  readonly bitsPerPosting: number;
  readonly postingBlockCount: number;
  readonly postingBlockSize: number;
}

/** Options for {@link MinHashLSH}. */
export interface MinHashLSHOptions {
  /** Number of bands; defaults to 20. */
  bands?: number;
  /** Rows per band; defaults to 5. */
  rows?: number;
}
