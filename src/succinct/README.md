# Succinct data structures (Part 26)

Static structures stored in space close to the information-theoretic minimum while
still answering queries in constant or logarithmic time. Built once from an input
(bit array, integer sequence, or tree) and never mutated.

```js
import {
  BalancedParenthesesTree,
  EliasFanoSequence,
  LoudsTree,
  RankSelectBitVector,
  WaveletMatrix,
  WaveletTree,
} from 'ds-app/succinct';

const bits = RankSelectBitVector.fromBits([1, 0, 1, 1, 0, 0, 1]);
bits.rank(4);          // 3 ones in [0, 4)
bits.select(2);        // 3, position of the third one
bits.validate();       // true

const ef = EliasFanoSequence.fromSequence([1, 4, 7, 1000]);
ef.rank(7);            // 3 values <= 7
ef.select(2);          // 7

const wt = WaveletTree.fromSequence([3, 1, 4, 1, 5], 6);
wt.rank(1, 4);         // 2 occurrences of 1 in [0, 4)
wt.quantile(0, 5, 2);  // 3, the third smallest symbol
wt.rangeCount(0, 5, 2, 4); // 2

const tree = BalancedParenthesesTree.fromParentArray([-1, 0, 0, 1]);
tree.parent(3);        // 1
tree.lca(2, 3);        // 0
tree.subtreeSize(1);   // 2

const louds = LoudsTree.fromParentArray([-1, 0, 0, 1]);
louds.degree(0);       // 2
louds.firstChild(1);   // 3
```

## Common API

- `BitVector`: `length`, `ones`, `zeros`, `bitSize`, `get`, `rank`, `select`,
  `validate`, `serialize`.
- `WaveletIndex`: `length`, `alphabetSize`, `bitSize`, `access`, `rank`,
  `select`, `quantile`, `rangeCount`, `validate`, `serialize`.
- `SuccinctTree`: `size`, `root`, `bitSize`, `parent`, `firstChild`,
  `nextSibling`, `degree`, `depth`, `subtreeSize`, `lca`, `validate`,
  `serialize`. `LoudsTree` throws `UnsupportedError` for `subtreeSize` and `lca`.

`rank(i)` counts occurrences in `[0, i)`; `select(k)` is 0-based and returns
`undefined` past the end. Wavelet symbols live in `[0, alphabetSize)`;
`quantile(lo, hi, k)` uses a 0-based `k`; `rangeCount` takes a closed symbol
range. Succinct tree handles are preorder indices (`BalancedParenthesesTree`) or
level-order indices (`LoudsTree`).

## Complexity

| Structure | Build | `rank` | `select` | Other queries | Space (bits) |
|-----------|-------|--------|----------|---------------|--------------|
| `RankSelectBitVector` | O(n) | O(1) | O(1) | `get` O(1) | n + o(n) |
| `EliasFanoSequence` | O(n) | O(log(U/m)) | O(1) | `get` O(1), `lowerBound` O(log(U/m)) | m log(U/m) + 2m + o(m) |
| `WaveletTree` | O(n log σ) | O(log σ) | O(log σ) | `access`, `quantile`, `rangeCount` O(log σ) | n log σ + o(n log σ) |
| `WaveletMatrix` | O(n log σ) | O(log σ) | O(log σ) | same as the tree with a contiguous layout | n log σ + o(n log σ) |
| `BalancedParenthesesTree` | O(n) | — | — | `depth` O(1); `parent`, `firstChild`, `nextSibling` O(1); `subtreeSize`, `lca`, matching parentheses O(log n); `degree` O(deg(v)) | 2n + O((n / 256) log n) |
| `LoudsTree` | O(n) | — | — | `parent`, `firstChild`, `nextSibling`, `degree` O(1); `depth` O(depth(v)) | 2n + o(n) |

Definitions: `n` is the bit-vector length, sequence length, or node count; `m` is
the number of stored Elias-Fano values; `U` is the universe (`max + 1` by
default); `σ` is the alphabet size. Bits are packed into `Uint32Array` words.

## Notes

- **Rank/select:** a 512-bit superblock directory, a 64-bit block directory (16-bit
  relative counts), and per-word popcount give O(1) `rank`; `select` samples every
  512th occurrence and scans a bounded neighbourhood, so it is O(1) in the word
  model. `bitSize` includes every directory.
- **Elias-Fano:** values are split into a unary high part stored in a
  `RankSelectBitVector` and a packed fixed-width low part. `select` is O(1) through
  the high bit vector; `rank`/`lowerBound` locate the high bucket in O(1) and
  binary-search only that bucket, which holds at most `2^l = O(U/m)` values.
- **Wavelet tree / matrix:** each level is a rank/select bit vector over the current
  partition. The tree stores one vector per node and prunes empty branches; the
  matrix stores all levels contiguously and maps positions with `zeros + rank1`.
- **Balanced parentheses:** the DFS is stored as 2n bits. A rank/select vector
  answers depth and node lookups; block minima/maxima plus a segment tree answer
  matching-parenthesis and range-minimum queries. This is the documented O(log n)
  simple variant; the directories are O((n / 256) log n) bits.
- **LOUDS:** writes each level-order degree in unary. Parent, first child, next
  sibling, and degree are rank/select formulas over the 2n-bit sequence.
- All builders validate their input: bits must be 0/1, Elias-Fano values strictly
  increasing, wavelet symbols in range, and trees single-rooted and acyclic.
