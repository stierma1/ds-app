# string-search — single-pattern exact matching

Preprocessed single-pattern matchers for exact substring search. A matcher is
built once over a pattern and can scan many texts; multi-pattern matching is
Part 22 (`AhoCorasick`) and search over a fixed text is Part 23 (`SuffixIndex`).
The module ships:

- `KnuthMorrisPratt` — failure-function scan with no text backup.
- `BoyerMoore` — bad-character and strong good-suffix shifts with Galil's rule.
- `BoyerMooreHorspool` — bad-character-only Boyer-Moore.
- `Sunday` — quick search over the character just after the window.
- `RabinKarp` — rolling hash with per-window verification, plus `multi`.
- `ZMatcher` — concatenate pattern, sentinel, and text, then run the Z algorithm.
- `ShiftOr` — bit-parallel state, one 32-bit word per 32 pattern symbols, plus
  `approximate`.
- `TwoWay` — Crochemore-Perrin critical factorization with constant extra space.
- `indexOf`, `zArray`, and `failureFunction` — standalone helpers over code units.

A matcher is **not** a `Container`: it stores a pattern, not a collection.
`validate()` recomputes the algorithm tables and compares them with the stored
ones.

## Contract

```ts
export interface PatternMatcher {
  readonly pattern: string;
  first(text: string, from?: number): number;
  search(text: string, from?: number): number[];
  count(text: string, from?: number): number;
  matches(text: string, from?: number): IterableIterator<number>;
  validate(): true | string;
}

export interface MatcherOptions {
  alphabet?: 'binary' | 'ascii' | 'unicode'; // default 'unicode'
  caseSensitive?: boolean;                   // default true
  overlapping?: boolean;                     // default true
}

export function indexOf(text: string, pattern: string, from?: number): number;
export function zArray(s: string): Int32Array;
export function failureFunction(pattern: string): Int32Array;
```

- `first` returns `-1` when no match starts at or after `from`.
- `search` returns ascending start positions. With `overlapping: false` it
  returns the leftmost non-overlapping set; the remaining occurrences are
  consumed lazily.
- `matches` is lazy; stopping the consumer stops the scan.
- An empty pattern throws `RangeError`; a non-integer or negative `from` throws.
- Positions are code-unit offsets. `alphabet: 'unicode'` switches to
  code-point offsets, so surrogate pairs count once and match as one symbol.
- `alphabet: 'binary'` rejects anything except `0` and `1`; `'ascii'` rejects
  code units `>= 0x80`.
- `caseSensitive: false` folds one code point at a time with a length-preserving
  rule (the same rule used by the trie modules), so offsets stay aligned.
- Case folding does not change the alphabet gate: the original text and pattern
  must still satisfy the configured alphabet.
- `RabinKarp.multi(text, patterns, options?)` returns a `Map` from each distinct
  pattern to its ascending matches, scanning the text once per distinct pattern
  length. Duplicate pattern strings share one result entry.
- `ShiftOr.approximate(text, k, from?)` returns starts of approximate
  occurrences with at most `k` insertions, deletions, or substitutions. It
  reports the leftmost alignment ending at each position whose edit distance is
  at most `k`, deduplicated and sorted. `ShiftOr.approximate(pattern, text, k,
  options?)` is the static convenience form.

## Example

```js
import { BoyerMoore, KnuthMorrisPratt } from 'ds-app/string-search';

const bm = new BoyerMoore('needle');
bm.first('haystack with a needle in it');   // 16
bm.search('needle needle');                 // [0, 7]
bm.validate();                              // true

const kmp = new KnuthMorrisPratt('aa');
kmp.search('aaaa');                         // [0, 1, 2]
kmp.count('aaaa');                           // 3

const kmpNoOverlap = new KnuthMorrisPratt('aa', { overlapping: false });
kmpNoOverlap.search('aaaa');                // [0, 2]
```

## Complexity

`n` is text length, `m` pattern length, `σ` alphabet size, `w` the machine word
(32 bits), `Σm` the total length of a `RabinKarp.multi` pattern set, and `P`
the number of distinct pattern lengths in that set.

| Matcher | Preprocessing | Search (worst) | Search (average) | Extra space |
|---------|---------------|----------------|------------------|-------------|
| `KnuthMorrisPratt` | O(m) | O(n) | O(n) | O(m) |
| `BoyerMoore` | O(m + σ) | O(n + m) with Galil's rule | O(n/m) best, sublinear typical | O(m + σ) |
| `BoyerMooreHorspool` | O(m + σ) | O(n·m) | sublinear typical | O(σ) |
| `Sunday` | O(m + σ) | O(n·m) | sublinear typical | O(σ) |
| `RabinKarp` | O(m) | O(n·m) from verifying hash hits | O(n + m) expected | O(1) |
| `ZMatcher` | O(m) | O(n + m) | O(n + m) | O(n + m) |
| `ShiftOr` | O(m + σ) | O(n·⌈m/w⌉) | O(n·⌈m/w⌉) | O(σ·⌈m/w⌉) words |
| `ShiftOr.approximate` | O(m + σ) | O(n·m) | O(n·m) | O(m) |
| `TwoWay` | O(m) | O(n) | O(n) | O(1) |
| `RabinKarp.multi` | O(Σm + σ) | O(n·P + Σm) plus verification on hash hits | O(n·P + Σm) expected | O(Σm) |

Extra space excludes the stored pattern. In `unicode` mode a text containing
surrogate pairs adds an O(m) ring of decoded code points (see Notes).

## Notes

- **KMP:** the failure function never moves the text cursor backwards, which
  makes it the natural choice for streams.
- **Boyer-Moore family:** the window is checked right to left. `BoyerMoore`
  combines bad-character and good-suffix shifts; Horspool and Sunday keep only
  one shift table and are usually the fastest practical matchers on natural
  language. `BoyerMoore` applies Galil's rule: after a full match it shifts by
  the period and skips the prefix already known to match, so reporting every
  occurrence is O(n + m) even on `a^m` in `a^n`.
- **Rabin-Karp:** the rolling hash is only a filter; every candidate window is
  verified symbol by symbol, so a collision never produces a false match.
  `multi` groups patterns by length and scans the text once per group.
- **Z algorithm:** `zArray` is exported on its own because Part 23 reuses it.
  `ZMatcher` uses a private sentinel that cannot occur in the encoded alphabet.
- **Shift-Or:** bit `i` records whether the pattern prefix of length `i + 1`
  ends at the current text position. Patterns longer than 32 symbols carry
  between words, so multiword state is exact.
- **Approximate Shift-Or:** the implementation keeps one DP column per pattern
  position and tracks the start of the cheapest alignment, so it reports start
  offsets rather than end offsets.
- **Two-Way:** maximal suffixes in both orders give the critical factorization.
  In the short-period case the scan remembers the `m - p` prefix already known
  to match after a full match or a left-half mismatch, which keeps overlapping
  matches linear. Preprocessing stores only constants.
- **Text access:** matchers never encode the whole text. Code-unit alphabets
  and Unicode texts without surrogates are read through `charCodeAt`; a
  Unicode text containing surrogate pairs is decoded forward into a ring of
  `m + 1` code points, because code-point offsets cannot be addressed randomly
  in O(1) space. Each search still makes one O(n) validation and length pass.
  `ZMatcher` builds its O(n + m) concatenation as documented.
- **indexOf:** patterns up to 32 code units use the engine's
  `String.prototype.indexOf`; longer ones use a code-unit KMP scan, since
  engine searches can be O(n·m) on periodic inputs.
- **Validation:** each class recomputes its failure, shift, mask, hash, or
  critical-factorization tables and reports the first mismatch.

## Tests and benchmarks

`tests/unit/string-search.test.ts` differential-tests every matcher against a
naive scanner on random and adversarial binary, ASCII, and Unicode texts,
including surrogate pairs, periodic patterns, case folding, `from` offsets,
overlapping and non-overlapping modes, and multiword Shift-Or. It also covers
`RabinKarp.multi`, approximate matching bounds, the documented errors, and
corruption detection. Run `npm run benchmark:phase7-string-search` for build,
search, validation, multi-pattern, and approximate timings on random and
adversarial texts.
