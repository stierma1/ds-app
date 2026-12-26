export {
  Index,
  InvertedIndex,
  RetrievalSolver,
  SearchIndex,
  TextRetrievalIndex,
  TextRetrievalSolver,
} from "./text-retrieval-index.ts";
export { PostingList } from "./posting-list.ts";
export {
  BM25,
  bm25Idf,
  bm25Score,
  bm25TermScore,
} from "./bm25.ts";
export type { BM25Options } from "./bm25.ts";
export {
  foldTerm,
  tokenize,
  tokenizeResolved,
} from "./tokenization.ts";
export type { ResolvedTokenizeOptions } from "./tokenization.ts";
export {
  editDistance,
  encodeWordVector,
  levenshtein,
  levenshteinDistance,
  vectorLevenshtein,
} from "./edit-distance.ts";
export {
  MinHashLSH,
  jaccardSimilarity,
  minhashSignature,
  minhashSimilarity,
  shingles,
} from "./minhash.ts";
export { CompletionTrie } from "./completion.ts";
export type {
  CompleteOptions,
  CompletionSuggestion,
  DocId,
  DocumentInput,
  EditSuggestion,
  IndexedDocument,
  IndexStats,
  MinHashLSHOptions,
  NearDuplicateOptions,
  NearDuplicatePair,
  PhraseOptions,
  Posting,
  PostingListOptions,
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

import type { DocumentInput, TextRetrievalOptions } from "./types.ts";
import { TextRetrievalIndex } from "./text-retrieval-index.ts";

/** Standalone convenience wrapper around {@link TextRetrievalIndex.build}. */
export function buildIndex(
  documents: Iterable<DocumentInput>,
  options?: TextRetrievalOptions,
): TextRetrievalIndex {
  return TextRetrievalIndex.build(documents, options);
}
