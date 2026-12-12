/**
 * WORKSTREAM W6 — B-Trees, Tries & Suffix Indexes
 *
 * Owner: W6 builder (Suffix Structures). This file and every file under
 * demo/src/structures/suffix/ belong to W6.
 *
 * Module notes
 * ------------
 * `SuffixArray`, `LCPArray`, `SuffixTree` and `FMIndex` are indexes over ONE fixed text — there is
 * no insert, and `clear()` destroys the text. Their shared `SuffixIndex` surface lives in
 * `shared.ts`, so the adapters differ only in seed text and visualization. `FMIndex` (added by W9
 * alongside Phase 7) has its own views in `fm-table.ts`: the BWT with C[] and rank checkpoints, the
 * backward search and the LF locate walk.
 *
 * Visualization is the richest in the module and entirely derived from public accessors:
 * `table.ts` builds the suffix table (`i | suffix | SA[i] | LCP[i] | BWT`) from
 * `suffixArray()`/`lcpArray()`/`bwt()`, re-runs the binary search to show `[lo, hi)` narrowing,
 * and highlights match/repeat regions on the text. `nodes.ts` reads the suffix tree's private
 * `root` for the real edge-labelled drawing and recovers labels from the public `text`.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { fmIndex } from "./fm-index.ts";
import { lcpArray } from "./lcp-array.ts";
import { suffixArray } from "./suffix-array.ts";
import { suffixTree } from "./suffix-tree.ts";

export const group: StructureGroup = {
  module: "suffix",
  phase: 5,
  title: "Suffix Structures",
  blurb:
    "Suffix array, suffix tree, LCP array and the FM-index over a fixed text, with substring search, repetition analysis, the BWT and backward search.",
  owner: "W6",
  structures: [suffixArray, lcpArray, suffixTree, fmIndex],
};
