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
tree.parent(2);        // 1 (preorder handle 2 is input node 3)
tree.lca(2, 3);        // 0
tree.subtreeSize(1);   // 2

const louds = LoudsTree.fromParentArray([-1, 0, 0, 1]);
louds.degree(0);       // 2
louds.firstChild(1);   // 3
```

## Common API

- `BitVector`: `length`, `ones`, `zeros`, `bitSize`, `get`, `rank`, `select`,
  `validate`, `serialize`. `RankSelectBitVector` also has `fromBits`, `fromWords`,
  `word(i)` (the raw packed 32-bit word, least significant bit first), and `toArray`.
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
| `RankSelectBitVector` | O(n) | O(1) | O(log n) worst, O(1) on dense occurrences | `get` O(1) | n + o(n) (≈ 1.07n) |
| `EliasFanoSequence` | O(n) | O(log(U/m)) | O(1) | `get` O(1), `lowerBound` O(log(U/m)) | m log(U/m) + 2m + o(m) |
| `WaveletTree` | O(n log σ) | O(log σ) | O(log σ) | `access`, `quantile`, `rangeCount` O(log σ) | n log σ + o(n log σ) |
| `WaveletMatrix` | O(n log σ) | O(log σ) | O(log σ) | same as the tree with a contiguous layout | n log σ + o(n log σ) |
| `BalancedParenthesesTree` | O(n) | — | — | `depth`, `firstChild` O(1); `parent`, `nextSibling`, `subtreeSize`, `lca`, matching parentheses O(log n); `degree` O(deg(v) log n) | 2n + o(n) (≈ 2.3n) |
| `LoudsTree` | O(n) | — | — | `parent`, `firstChild`, `nextSibling`, `degree` O(1); `depth` O(depth(v)) | 2n + o(n) (≈ 2.14n) |

Definitions: `n` is the bit-vector length, sequence length, or node count; `m` is
the number of stored Elias-Fano values; `U` is the universe (`max + 1` by
default); `σ` is the alphabet size. Bits are packed into `Uint32Array` words.

## Notes

- **Rank/select:** a 65536-bit superblock directory (32-bit absolute counts), a
  256-bit block directory (16-bit counts relative to the superblock), and at most
  eight word popcounts give O(1) `rank`. `select` samples the position of every
  8192nd occurrence of each bit value; the samples bracket the answer, a binary
  search over the rank blocks between them finds its block, and at most eight words
  are scanned. That is O(1) when occurrences are dense and O(log n) in the worst
  case (long runs of the other bit between samples). The directories add about 7%,
  and `bitSize` includes every one. Lengths are limited to `2^32 - 1` bits.
- **Elias-Fano:** values are split into a unary high part stored in a
  `RankSelectBitVector` and a packed fixed-width low part. `select` is O(1) through
  the high bit vector; `rank`/`lowerBound` locate the high bucket in O(1) and
  binary-search only that bucket, which holds at most `2^l = O(U/m)` values.
- **Wavelet tree / matrix:** both store `⌈log σ⌉` rank/select bit vectors of length
  `n` and nothing per node or per symbol, so space is `n log σ + o(n log σ)` and build
  time does not depend on σ beyond `log σ`. The tree splits each symbol range at its
  midpoint and concatenates the nodes of each depth left to right, so a node is an
  interval of its level found with `rank` (positions already in a shallower leaf carry
  0 bits); the matrix orders each level by the previous level's bit and maps positions
  with `zeros + rank1`. Symbols are unsigned 32-bit integers: `alphabetSize` is at
  most `2^32`.
- **Balanced parentheses:** the DFS is stored as 2n bits. A rank/select vector
  answers depth and node lookups; the minimum excess of each 1024-position block,
  kept in a segment tree, plus byte-at-a-time scans inside blocks answer
  matching-parenthesis and range-minimum queries. This is the documented O(log n)
  simple variant; the block directory is at most four 32-bit words per 1024
  positions. `fromBits` accepts only a single tree (no forests such as `()()`).
- **LOUDS:** writes each level-order degree in unary. Parent, first child, next
  sibling, and degree are rank/select formulas over the 2n-bit sequence.
- All builders validate their input: bits must be 0/1, Elias-Fano values strictly
  increasing, wavelet symbols integers in range (never truncated), and trees
  single-rooted and acyclic. `deserialize` reports any invalid payload as `TypeError`.
