/**
 * TwoWay — Crochemore–Perrin: a critical factorisation instead of shift tables.
 *
 * The page draws the factorisation (left | right halves, critical position, local period) and the
 * two-phase comparison order the algorithm uses: right half forward, left half backward.
 */
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  COMMON_NOTE,
  createPage,
  matcherMethods,
  matcherState,
  renderMatcherView,
} from "./shared.ts";
import type { MatchPage } from "./shared.ts";

const SEED_TEXT = "abcabcabcabcabdabcabcabc";
const SEED_PATTERN = "abcabd";

export const twoWay = defineStructure<MatchPage>({
  meta: {
    id: "two-way",
    name: "TwoWay",
    module: "string-search",
    phase: 7,
    family: "Critical-factorisation string matcher",
    summary:
      "Splits the pattern at a critical position, compares the right half forward and the left half backward, and shifts by the pattern's local period — linear time with O(1) extra space.",
    useCases:
      "Two-Way is the algorithm you pick when memory is the constraint rather than time: it matches in O(n) worst case while storing nothing but a handful of integers, which is why it (and its cousin Two-Way with a suffix automaton) is the default in glibc's `memmem` and in several embedded C libraries. Reach for it in firmware, kernel code, and any library that cannot allocate an alphabet-sized shift table per pattern, and on hostile input where Boyer–Moore's quadratic case is unacceptable. It exploits periodicity instead: a periodic pattern lets it shift by the period and skip the prefix it already knows matches. Compared with KMP it uses O(1) instead of O(m) space and is usually faster in practice on periodic data; compared with Boyer–Moore it gives up sublinear average behaviour but keeps the worst-case guarantee at a fraction of the memory.",
    complexity: [
      { operation: "preprocessing", bound: "O(m)", note: "maximal-suffix passes over the pattern" },
      { operation: "search", bound: "O(n)", note: "worst case, no alphabet dependence" },
      { operation: "space", bound: "O(1)", note: "beyond the pattern itself — the selling point" },
      { operation: "all occurrences", bound: "O(n)", note: "the memory variable skips a known-matching prefix" },
      { operation: "preprocessing space", bound: "O(1)", note: "no tables, only critPos / period / memory" },
    ],
    caveats: [
      "Harder to explain and to debug than KMP; the critical factorisation has no intuitive one-line description.",
      "No character skipping, so on natural-language text it inspects more characters than Boyer–Moore.",
      "Correctness depends on the critical position and period being computed exactly — an off-by-one in the maximal-suffix pass produces missed matches, not just slow ones.",
      "The page recomputes the factorisation with the library's maximal-suffix code (its fields are private) and verifies the resulting match list against `search()`.",
    ],
    state: "plain",
    tags: ["two-way", "crochemore", "perrin", "critical factorisation", "constant space"],
  },
  factory: {
    create: () => createPage("two-way", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in "abcabcabcabcabdabcabcabc". The pattern ends in a non-periodic "d", so the factorisation has a short period and the left-half comparisons reuse "abc" — exactly the repetition the shift exploits.`,
  },
  methods: matcherMethods(),
  visualizer: {
    view: "sliding window · alignment trace · critical factorisation",
    note:
      COMMON_NOTE +
      " The critical position and local period are REBUILT with the library's maximal-suffix / reverse-maximal-suffix passes (private fields); the comparison order drawn is the same right-half-then-left-half order the implementation uses.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
