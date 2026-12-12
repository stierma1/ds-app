# Part 23 — Suffix Trees and Suffix Arrays

**Module:** `ds-app/suffix` · **Source:** `src/suffix/` · **Status:** done

## Scope

Indexes over a fixed text for substring search and string analysis: suffix
trees, suffix arrays, LCP arrays, and the FM-index. All implementations expose
`SuffixIndex`, which extends the shared `StringIndex` contract.

## Common API

```ts
import type { StringIndex } from 'ds-app/core';

export interface SuffixIndex extends StringIndex {
  readonly text: string;
  longestCommonSubstring(other: StringIndex): {
    startA: number;
    startB: number;
    length: number;
  };
  lcp(i: number, j: number): number;
  bwt(): { last: string; primaryIndex: number };
}

export interface SuffixOptions {
  terminator?: string;
  alphabet?: 'binary' | 'ascii' | 'unicode';
}
```

### Semantics

- `textLength`, `contains`, `count`, `search`, `longestRepeatedSubstring`,
  `suffixArray`, and `lcpArray` come from
  [`StringIndex`](./00-common-contract.md#string-index); an empty pattern
  throws `RangeError`.
- `text` exposes the indexed text. It is fixed after construction, except that
  `clear()` resets the index to the empty text. The index does not store the
  text as elements, so `size` is `textLength` and iteration yields suffix start
  positions in suffix-array order.
- `search(pattern)` returns start positions in ascending order.
- `count(pattern)` returns the number of occurrences without materializing them.
- `longestRepeatedSubstring` returns the leftmost longest repeat on ties and
  `{ start: 0, length: 0 }` when the text has no repeat.
- `longestCommonSubstring` finds the longest string occurring in both texts,
  not necessarily a suffix of either, and returns the earliest pair
  (lexicographically by `startA` then `startB`) on ties. When the other index
  exposes `text`, a generalized suffix array is used; otherwise the method falls
  back to containment-based binary search. The fallback treats a `RangeError`
  from the other index as "not present" rather than propagating it.
- `lcp(i, j)` returns the longest common prefix length of the suffixes starting
  at `i` and `j`.
- `bwt()` returns the Burrows-Wheeler last column over the text plus one
  terminator (`last.length === textLength + 1`) and the row of suffix zero, so
  inversion recovers `text + terminator`. The terminator must be one code unit
  and must not occur in the text, but it may sort anywhere among the text's
  characters; it takes its normal lexicographic position in the BWT.
- `validate()` checks suffix order, LCP consistency, the cached size, the rank
  array, the RMQ sparse table, and (for suffix trees) edge-label content,
  suffix-link depths, and cached-leaf-count invariants.

## Implementations and complexity

| Implementation | Build | `search` | `count` (no report) | Longest repeat | Space |
|----------------|-------|----------|---------------------|----------------|-------|
| `SuffixTree` (Ukkonen) | O(n) constant alphabet, O(n log σ) general | O(m + k log k) | O(m) with cached subtree counts | O(n) | O(n) |
| `SuffixArray` (prefix doubling) | O(n log n) | O(m log n + k log k) | O(m log n) | O(n) | O(n) |
| `SuffixArray` (SA-IS) | O(n) | O(m log n + k log k) | O(m log n) | O(n) | O(n) |
| `LCPArray` (Kasai) | O(n) | O(m log n + k log k) | O(m log n) | O(n) | O(n) |
| `FMIndex` | O(n log σ) | O(m log σ + k log k) | O(m log σ) | O(n) | O(n) plus `n log σ` BWT bits |

Definitions: `n` = text length, `m` = pattern length, `k` = number of
occurrences, `σ` = alphabet size. `search` sorts the reported start positions
because suffix-array order is not text order. `lcp(i, j)` is O(1) after an
`O(n log n)` sparse-table RMQ preprocessing that is built lazily on the first
`lcp` query or `validate()` call, so construction itself stays linear for SA-IS
and the LCP array (`O(n log σ)` for the Ukkonen tree on a general alphabet). The
lazy preprocessing adds `O(n log n)` auxiliary space once used; the shared Part
17 `RangeMinimumQuery` can replace the private table (its current implementation
also uses a sparse table).

### Notes

- **Suffix tree (Ukkonen):** builds in linear time on a constant alphabet with
  implicit suffix links. Search follows edge labels in `O(m)` and then reports
  all leaves in the subtree. Space has a large constant; the implementation
  stores edge ranges, not copied substrings.
- **Suffix array (prefix doubling):** sorts suffixes by doubling the compared
  prefix length; `O(n log n)` time and `O(n)` space.
- **SA-IS:** induces the suffix array in linear time using LMS substrings.
  Passing `{ algorithm: "doubling" }` selects the prefix-doubling implementation
  instead, which is useful for differential tests and small alphabets.
- **LCP array (Kasai):** computes LCPs between adjacent suffixes in `O(n)`.
  The module lazily builds its own sparse table, so `lcp(i, j)` is `O(1)` after
  the first query using the same sparse-table technique as Part 17.
- **FM-index:** stores the BWT in a Part 26 wavelet tree over rank/select bit
  vectors, plus a cumulative symbol table and suffix-array samples at every
  32nd text position. Backward search scans the pattern right to left, so
  counting never touches the text; each step costs one wavelet `rank` in
  `O(log σ)`. Reporting maps every matched row back to a text position through
  the LF mapping and at most 32 steps to a sample. Because Part 26 ships in
  Phase 7, the FM-index is the one Part 23 structure delivered with that phase.
- `search` on a suffix array uses binary search over suffix order. Each step
  compares up to `m` code units, so the lower and upper bounds are found in
  `O(m log n)`; the implementation does not use the LCP array to accelerate the
  bounds.

## Example

```js
import { FMIndex, SuffixArray } from 'ds-app/suffix';

const index = new SuffixArray('mississippi');
index.search('issi');   // [1, 4]
index.count('issi');    // 2
index.contains('miss'); // true
index.longestRepeatedSubstring(); // { start: 1, length: 4 } -> 'issi'
index.suffixArray();    // Int32Array of suffix starts
index.validate();       // true

const fm = new FMIndex('mississippi');
fm.count('issi');       // 2, backward search without reporting
fm.search('issi');      // [1, 4]
fm.bwt().last;          // 'ipssm\0pissii'
fm.validate();          // true
```

## Conformance checklist

- `search`/`count` are differential-tested against a brute-force scanner for
  random and adversarial texts (single character, periodic, Unicode).
- Suffix-tree and suffix-array results agree on all patterns.
- LCP values match direct character comparison for adjacent and arbitrary
  suffixes.
- `longestRepeatedSubstring` and `longestCommonSubstring` match brute force on
  small inputs.
- BWT inversion recovers the original text.
- The FM-index agrees with the suffix array and the brute-force scanner, and
  its `count` never locates occurrences.
- `validate()` detects a misordered suffix, an inconsistent LCP, a broken
  suffix-tree edge, and corrupted BWT, cumulative, sample, or primary-row data.
