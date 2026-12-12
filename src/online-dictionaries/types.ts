import type { OrderedMap } from "../core/index.ts";

/**
 * Lexicographic order used by a string dictionary. `codeunit` compares UTF-16
 * code units (JavaScript's native string order); `codepoint` compares Unicode
 * code points, so a supplementary-plane character sorts after every BMP
 * character regardless of its surrogate encoding.
 */
export type StringCollation = "codeunit" | "codepoint";

/** Options shared by the online string dictionaries. */
export interface StringDictionaryOptions {
  /** Lexicographic order; defaults to `codeunit`. */
  collation?: StringCollation;
}

/** Options for {@link StringBTree}. */
export interface StringBTreeOptions extends StringDictionaryOptions {
  /**
   * Maximum number of entries stored in one B-tree node, which is also the
   * simulated block size `B`. Defaults to 32 and must be at least 2.
   */
  blockSize?: number;
}

/**
 * Ordered dictionary over variable-length string keys with longest-prefix
 * queries. The shared `OrderedMap` members provide ascending iteration, order
 * statistics, and predecessor/successor queries.
 */
export interface StringDictionary<V = string> extends OrderedMap<string, V> {
  /** Longest stored key that is a prefix of `key`, with its value. */
  longestPrefix(key: string): [string, V] | undefined;
  /** Entries whose keys have `prefix`, in ascending order. */
  prefixRange(prefix: string): IterableIterator<[string, V]>;
  /**
   * Longest common prefix length of two stored keys, measured in collation
   * units (code units or code points). Throws `RangeError` if either key is
   * absent.
   */
  lcp(a: string, b: string): number;
}
