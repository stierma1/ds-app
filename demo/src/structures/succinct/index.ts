/**
 * WORKSTREAM W9 — Phase 7 — Succinct Structures
 *
 * Registered ids (6), in teaching order:
 *   - balanced-parentheses-tree
 *   - elias-fano-sequence
 *   - louds-tree
 *   - rank-select-bit-vector
 *   - wavelet-matrix
 *   - wavelet-tree
 *
 * Every structure here is an index of bits under a rank/select interface; space
 * is counted in bits, not entries. Each adapter reads the live `_bits` /
 * `_levels` / `_high` vectors and says whether the tree shape was reconstructed
 * from the library's own parent array or replayed from the documented split.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { balancedParenthesesTree } from "./balanced-parentheses-tree.ts";
import { eliasFanoSequence } from "./elias-fano-sequence.ts";
import { loudsTree } from "./louds-tree.ts";
import { rankSelectBitVector } from "./rank-select-bit-vector.ts";
import { waveletMatrix } from "./wavelet-matrix.ts";
import { waveletTree } from "./wavelet-tree.ts";

export const group: StructureGroup = {
  module: "succinct",
  phase: 7,
  title: "Succinct Structures",
  blurb:
    "Rank/select bit vectors, balanced parentheses, LOUDS, wavelet trees and matrices, and Elias–Fano sequences: near-information-theoretic indexes with rank and select primitives.",
  owner: "W9",
  structures: [
    balancedParenthesesTree,
    eliasFanoSequence,
    loudsTree,
    rankSelectBitVector,
    waveletMatrix,
    waveletTree,
  ],
};
