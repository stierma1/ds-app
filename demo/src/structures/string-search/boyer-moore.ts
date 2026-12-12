/**
 * BoyerMoore — right-to-left window scan with the bad-character and strong good-suffix rules.
 *
 * The teaching content is the two tables and the max() between them, so the page reads both
 * (recomputed from the pattern with the library's formulas — they are private in the library) and
 * highlights the rule that produced each shift.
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

const SEED_TEXT = "the quick brown fox jumps over the lazy dog";
const SEED_PATTERN = "the";

export const boyerMoore = defineStructure<MatchPage>({
  meta: {
    id: "boyer-moore",
    name: "BoyerMoore",
    module: "string-search",
    phase: 7,
    family: "Right-to-left string matcher",
    summary:
      "Preprocesses the pattern into a bad-character table and a good-suffix table, then scans the text window right to left and jumps by the larger of the two shifts.",
    useCases:
      "Boyer–Moore is the matcher behind `grep` and most editor Find dialogs because it is sublinear on natural language: a mismatch late in the window lets it skip several characters at once, so average search cost is closer to O(n/m) than O(n). Reach for it when the pattern is long and the alphabet is large — log scanning, intrusion-detection rules that look for literal byte strings, spam and phishing keyword filters, and DNA motif search (where the four-letter alphabet weakens the shifts but they are still useful). Its worst case is O(n·m) for a naive implementation, and the strong good-suffix rule plus Galil's rule bring the guarantee back to O(n + m), which is why this library's version reports every occurrence without going quadratic. Compared with KMP, Boyer–Moore pays for two tables but usually inspects far fewer characters; compared with a suffix array or FM-index it is the right choice for one pattern and a text you never index, and the wrong one for repeated queries over the same corpus.",
    complexity: [
      { operation: "preprocessing", bound: "O(m + σ)", note: "bad-character table; the good-suffix pass is O(m)" },
      { operation: "search, average", bound: "O(n/m) to O(n)", note: "sublinear on natural text; each mismatch skips a block" },
      { operation: "search, worst case", bound: "O(n + m)", note: "with strong good-suffix + Galil's rule, as implemented" },
      { operation: "search, naive variant", bound: "O(n·m)", note: "bad-character rule alone, adversarial periodic input" },
      { operation: "space", bound: "O(m + σ)", note: "two integer tables" },
      { operation: "all occurrences", bound: "O(n + m)", note: "Galil's rule skips the suffix already known to match" },
    ],
    caveats: [
      "The classic bad-character-only variant is O(n·m) on inputs like \"aaaa…\" with pattern \"baaa\"; the good-suffix table is what restores the linear bound.",
      "Tables are sized by the alphabet. A unicode alphabet gives a sparse map, not a dense array, so lookups cost a hash instead of an index.",
      "The scan reads the window right to left, so it is a poor fit for streaming input that can only be read forward; use KMP or a DFA there.",
      "The page's tables are recomputed from the pattern (the library keeps them private); positions are code-point offsets.",
    ],
    state: "plain",
    tags: ["boyer-moore", "string matching", "bad character", "good suffix", "sublinear"],
  },
  factory: {
    create: () => createPage("boyer-moore", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in "${SEED_TEXT}". It matches at 0 and at 31, so you can watch a full match, a Galil shift, and ordinary mismatches in one run.`,
  },
  methods: matcherMethods(),
  visualizer: {
    view: "sliding window · alignment trace · bad-character and good-suffix tables",
    note:
      COMMON_NOTE +
      " Boyer–Moore compares from the right end of the window; the shift is max(bad-character, good-suffix), and the trace's rule column names the rule that won each time.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
