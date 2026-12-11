import type { Serializable } from "../core/index.ts";

/**
 * Rank/select bit vector: a static sequence of bits with constant-time rank and
 * select that is O(1) with a select directory or O(log n) by binary search over rank
 * blocks. Positions are 0-based; `rank(i)` counts
 * bits in the half-open prefix `[0, i)` and `select(k)` returns the position of the
 * k-th occurrence (0-based) or `undefined` past the end.
 */
export interface BitVector extends Serializable {
  readonly length: number;
  readonly ones: number;
  readonly zeros: number;
  readonly bitSize: number;
  get(i: number): 0 | 1;
  rank(i: number, bit?: 0 | 1): number;
  select(k: number, bit?: 0 | 1): number | undefined;
  validate(): true | string;
}

/**
 * Succinct ordinal tree. Node handles are integers assigned in preorder
 * (`BalancedParenthesesTree`) or level order (`LoudsTree`).
 */
export interface SuccinctTree extends Serializable {
  readonly size: number;
  readonly root: number;
  readonly bitSize: number;
  parent(v: number): number | undefined;
  firstChild(v: number): number | undefined;
  nextSibling(v: number): number | undefined;
  degree(v: number): number;
  depth(v: number): number;
  subtreeSize(v: number): number;
  lca(a: number, b: number): number;
  validate(): true | string;
}

/**
 * Shared surface of `WaveletTree` and `WaveletMatrix`. Symbols are integers in
 * `[0, alphabetSize)`; `quantile(lo, hi, k)` is the 0-based k-th smallest symbol in
 * `sequence[lo, hi)`, and `rangeCount` counts symbols in the closed range
 * `[minSymbol, maxSymbol]` inside `sequence[lo, hi)`.
 */
export interface WaveletIndex extends Serializable {
  readonly length: number;
  readonly alphabetSize: number;
  readonly bitSize: number;
  access(i: number): number;
  rank(symbol: number, i: number): number;
  select(symbol: number, k: number): number | undefined;
  quantile(lo: number, hi: number, k: number): number;
  rangeCount(
    lo: number,
    hi: number,
    minSymbol: number,
    maxSymbol: number,
  ): number;
  validate(): true | string;
}
