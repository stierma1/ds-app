import type { Container } from "../core/index.ts";

/**
 * Character universe hint for a trie. `binary` accepts only `0` and `1`, `ascii` accepts code
 * units up to `0x7f`, and `unicode` (the default) accepts every JavaScript string.
 */
export type TrieAlphabet = "binary" | "ascii" | "unicode";

/** Construction options shared by every string trie. */
export interface TrieOptions {
  /** Reject keys outside the selected alphabet; defaults to `unicode`. */
  alphabet?: TrieAlphabet;
  /**
   * When `false`, keys are case-folded with `toLowerCase()` one Unicode code point at a time,
   * keeping the UTF-16 length stable (a code point such as `"İ"` whose lowercase form changes
   * length is left unchanged). Defaults to `true`, meaning keys are stored as written. The same
   * rule is used by every trie and Aho-Corasick, so supplementary-plane letters fold too and match
   * offsets stay aligned. The empty string is always valid.
   */
  caseSensitive?: boolean;
}

/**
 * A string-keyed dictionary. `keys(prefix)` and its siblings return the stored keys under
 * `prefix` in lexicographic order; `longestPrefix` reports the longest stored key that is a
 * prefix of its argument.
 */
export interface Trie<V> extends Container<[string, V]> {
  readonly caseSensitive: boolean;
  readonly alphabet: TrieAlphabet;
  set(key: string, value: V): this;
  get(key: string): V | undefined;
  has(key: string): boolean;
  delete(key: string): boolean;
  keys(prefix?: string): IterableIterator<string>;
  values(prefix?: string): IterableIterator<V>;
  entries(prefix?: string): IterableIterator<[string, V]>;
  longestPrefix(key: string): [string, V] | undefined;
  startsWith(prefix: string): boolean;
}

/** One occurrence of a pattern in a searched text. `end` is exclusive. */
export interface PatternMatch<V> {
  start: number;
  end: number;
  value: V;
}

/**
 * Multi-pattern string index. Patterns are added first, `build()` finalizes the automaton, and
 * `search()` reports every occurrence, including overlaps, sorted by start position and then by
 * pattern length.
 */
export interface MultiPatternIndex<V> {
  add(pattern: string, value: V): this;
  build(): void;
  search(text: string): PatternMatch<V>[];
}
