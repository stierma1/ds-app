# suffix — suffix trees and suffix arrays

Static string indexes from Part 23. This module ships `SuffixTree`, `SuffixArray`,
`LCPArray`, and `FMIndex`, all implementing `SuffixIndex`, which extends the
shared `StringIndex` contract.

## Contract

```ts
interface SuffixIndex extends StringIndex {
  readonly text: string;
  longestCommonSubstring(other: StringIndex): {
    startA: number;
    startB: number;
    length: number;
  };
  lcp(i: number, j: number): number;
  bwt(): { last: string; primaryIndex: number };
}
```

`SuffixArray` and `SuffixTree` are built from a fixed text:

```ts
new SuffixArray("mississippi");
new SuffixArray("mississippi", { algorithm: "doubling" });
new SuffixTree("mississippi");
new LCPArray("mississippi");
new FMIndex("mississippi");
```

- `textLength`, `size`, `toArray`, and iteration. Iteration yields suffix start
  positions in suffix-array order; positions are code-unit offsets.
- `contains`, `count`, and `search`; an empty pattern throws `RangeError`.
  `search` returns occurrence starts in ascending order.
- `longestRepeatedSubstring` returns the leftmost longest repeat on ties, or
  `{ start: 0, length: 0 }` when no repeat exists.
- `longestCommonSubstring` accepts another `StringIndex` and returns the
  earliest pair on ties. When the other index exposes its `text` (every
  implementation here does), a generalized suffix array is built; otherwise the
  method falls back to containment-based binary search over this text. The
  fallback treats the other index's `RangeError` for an unsupported character as
  "not present".
- `lcp(i, j)` returns the longest common prefix length of the suffixes starting
  at `i` and `j`.
- `bwt()` returns the last column over the text plus one terminator and the row
  of the suffix starting at zero. `last.length === textLength + 1`, so inverting
  the BWT recovers `text + terminator`. The terminator sorts at its normal
  code-unit position and need not be the smallest character.
- `validate()` checks the cached size, suffix permutation, suffix order, Kasai
  LCP consistency, the rank array, the RMQ sparse table, and (for the tree) edge
  label content, suffix-link depths, leaf depths, and cached leaf counts.
- `serialize()` stores the text and options only; `deserialize` rebuilds the
  index. `clear()` resets the index to the empty text.

### Options

`alphabet` is `binary` (only `0`/`1`), `ascii` (code units at most `0x7f`), or
`unicode` (the default). The text and patterns are checked against it.

`terminator` defaults to `"\0"`, must be exactly one code unit, and must not
occur in the indexed text. It is used for the BWT output and as the human-facing
name of the internal unique sentinel that ends every suffix. The BWT places the
terminator at its normal lexicographic position, so it does not need to sort
before the text. Internally every text is encoded as positive ranks plus a
sentinel `0`, so the configured terminator does not affect suffix order.

## Implementations

| Implementation | Representation |
|----------------|----------------|
| `SuffixTree` | Ukkonen's implicit suffix tree with suffix links; edges are `[start, end]` ranges over the encoded text and leaves cache subtree counts. |
| `SuffixArray` | SA-IS by default; `algorithm: "doubling"` selects prefix doubling. |
| `LCPArray` | Kasai LCP array backed by an SA-IS suffix array. |
| `FMIndex` | BWT in a Part 26 wavelet tree, a cumulative symbol table, and suffix-array samples every 32 text positions; backward search counts, LF mapping locates. |

## Complexity

`n` is the text length, `m` the pattern length, `k` the number of occurrences,
and `σ` the alphabet size.

| Operation | `SuffixTree` | `SuffixArray` (doubling) | `SuffixArray` (SA-IS) | `LCPArray` | `FMIndex` |
|-----------|--------------|--------------------------|-----------------------|------------|-----------|
| Build | O(n) constant alphabet, O(n log σ) general | O(n log n) | O(n) | O(n) | O(n log σ) |
| `contains` | O(m) | O(m log n) | O(m log n) | O(m log n) | O(m log σ) |
| `count` | O(m) | O(m log n) | O(m log n) | O(m log n) | O(m log σ) |
| `search` | O(m + k log k) | O(m log n + k log k) | O(m log n + k log k) | O(m log n + k log k) | O(m log σ + k log k) |
| `lcp(i, j)` | O(1) after lazy preprocessing | O(1) after lazy preprocessing | O(1) after lazy preprocessing | O(1) after lazy preprocessing | O(1) after lazy preprocessing |
| `longestRepeatedSubstring` | O(n) | O(n) | O(n) | O(n) | O(n) |
| `longestCommonSubstring` | O(n + m) | O(n + m) | O(n + m) | O(n + m) | O(n + m) |
| `bwt` | O(n) | O(n) | O(n) | O(n) | O(n log σ) |
| Space | O(n) | O(n) | O(n) | O(n) | O(n) words plus `n log σ` BWT bits |

The suffix array and LCP array are O(n). `lcp(i, j)` uses a sparse table over the
LCP array that is built lazily on the first query or `validate()` call: queries
are then O(1), at the cost of O(n log n) auxiliary space. The shared Part 17
`RangeMinimumQuery` can replace the private sparse table; the current Part 17
implementation also uses a sparse table.

`FMIndex` stores the BWT of the text plus its terminator in a Part 26
`WaveletTree`, a cumulative table `C` where `C[s]` counts symbols smaller than
`s`, and the suffix-array position of every 32nd text offset. Backward search
uses `C` and wavelet `rank` and never scans the text; reporting walks the LF
mapping to a sample. The shared base still keeps the suffix array and Kasai LCP
array so `suffixArray`, `lcpArray`, `lcp`, and longest-substring queries match the
other indexes.

## Invariants

1. The suffix array is a permutation of `0..n-1` sorted by suffix.
2. `lcpArray()[0] === 0`, and each later entry is the LCP of consecutive
   suffixes in suffix-array order.
3. Every suffix tree leaf corresponds to exactly one suffix, including the
   internal sentinel; leaf depth equals `textLength + 1 - suffixStart`.
4. Internal tree nodes have at least two children, child keys equal the first
   code unit of their edge, and suffix links point to internal nodes.
5. Cached leaf counts equal the number of leaves in each subtree.
6. `search`, `count`, and `contains` agree across every implementation.

`validate()` returns the first violation as a string and never mutates. The test
suite calls it after construction and after deliberate corruption.

## Example

```js
import { FMIndex, SuffixArray, SuffixTree } from 'ds-app/suffix';

const index = new SuffixArray('mississippi');
index.search('issi');                // [1, 4]
index.count('issi');                 // 2
index.contains('miss');              // true
index.longestRepeatedSubstring();    // { start: 1, length: 4 } -> 'issi'
index.lcp(1, 4);                     // 4
index.suffixArray();                 // Int32Array of suffix starts
index.validate();                    // true

const tree = new SuffixTree('mississippi');
tree.search('issi');                 // [1, 4]

const fm = new FMIndex('mississippi');
fm.count('issi');                    // 2, backward search only
fm.search('issi');                   // [1, 4]
fm.bwt().last;                       // 'ipssm\0pissii'

const bw = index.bwt();
bw.last;                             // 'ipssm\0pissii'
bw.primaryIndex;                     // 5

index.longestCommonSubstring(new SuffixArray('ananasso'));
// { startA: 2, startB: 5, length: 2 } -> 'ss'
```

## Testing and benchmarks

- `tests/unit/suffix.test.ts` differential-tests every implementation against
  brute-force suffix sorting and substring scanning on randomized texts,
  including empty, single-character, periodic, binary, ASCII, and Unicode
  inputs. It covers `lcp` for all pairs, longest repeated and common substrings,
  BWT inversion, serialization round trips and malformed payloads, alphabet and
  terminator options, fresh-array copies, iterator invalidation after `clear`,
  and deliberate suffix-array, LCP, tree, and FM-index corruption.
- `npm run benchmark:phase5-suffix` compares SA-IS, prefix doubling, the
  Ukkonen tree, `LCPArray`, and `FMIndex` on 2,000, 10,000, and 50,000-character
  texts for construction, search, counting, misses, LCP queries, longest repeat,
  and BWT. It also runs single-character and periodic adversarial texts and
  compares SA-IS counting against a brute-force scanner.

The FM-index described in the Part 23 contract stores its BWT in a Part 26
wavelet tree; that Part 26 dependency was the only permitted forward one, and
the FM-index completes Phase 7.
