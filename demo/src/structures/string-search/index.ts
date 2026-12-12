/**
 * WORKSTREAM W9 — Phase 7 — String Matching
 *
 * Owner: W9 builder. This file and every file under demo/src/structures/string-search/
 * belong to W9.
 *
 * Module notes
 * ------------
 * `failureFunction`, `indexOf` and `zArray` are statics on the pages that use them (KMP, Sunday and
 * the Z matcher respectively).
 *
 * Every library matcher is a real class over a fixed pattern; the page's instance is a small harness
 * that owns the live matcher, the current text, and the step the stepper is showing. The alignment
 * trace and the preprocessing tables are rebuilt from the pattern (the library keeps them private)
 * and checked against the real `search()` result before drawing.
 */
import type { StructureGroup } from "../../registry/types.ts";
import { boyerMoore } from "./boyer-moore.ts";
import { boyerMooreHorspool } from "./boyer-moore-horspool.ts";
import { knuthMorrisPratt } from "./knuth-morris-pratt.ts";
import { rabinKarp } from "./rabin-karp.ts";
import { shiftOr } from "./shift-or.ts";
import { sunday } from "./sunday.ts";
import { twoWay } from "./two-way.ts";
import { zMatcher } from "./z-matcher.ts";

export const group: StructureGroup = {
  module: "string-search",
  phase: 7,
  title: "String Matching",
  blurb:
    "Single-pattern scanners — KMP, Boyer–Moore and its Horspool and Sunday variants, Rabin–Karp, Shift-Or, Two-Way and Z — with their failure-function helpers.",
  owner: "W9",
  structures: [boyerMoore, boyerMooreHorspool, knuthMorrisPratt, rabinKarp, shiftOr, sunday, twoWay, zMatcher],
};
