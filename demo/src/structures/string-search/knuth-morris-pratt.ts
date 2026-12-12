/**
 * KnuthMorrisPratt — the failure function is the lesson.
 *
 * The page reads the real table from the exported `failureFunction` static (same values as the
 * matcher's private LPS table for code-unit patterns) and draws how each mismatch reuses a border.
 */
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  COMMON_NOTE,
  createPage,
  failureStatic,
  matcherMethods,
  matcherState,
  renderMatcherView,
} from "./shared.ts";
import type { MatchPage } from "./shared.ts";

const SEED_TEXT = "the quick brown fox jumps over the lazy dog";
const SEED_PATTERN = "the";

export const knuthMorrisPratt = defineStructure<MatchPage>({
  meta: {
    id: "knuth-morris-pratt",
    name: "KnuthMorrisPratt",
    module: "string-search",
    phase: 7,
    family: "Failure-function string matcher",
    summary:
      "Precomputes, for every pattern prefix, the longest proper prefix that is also a suffix; on a mismatch the scan falls back to that border instead of re-reading the text.",
    useCases:
      "KMP is the matcher to reach for when the worst case matters: it is O(n + m) with no dependence on the alphabet, and it never moves backwards in the text, so it works on a stream, a socket, or a file read in chunks. That makes it the usual choice for protocol/frame parsing, byte-stream intrusion detection, and any `indexOf` implementation that cannot afford a quadratic adversary — this library's own `indexOf` falls back to KMP for patterns longer than 32 units for exactly that reason. The failure table is also the basis of the Aho–Corasick automaton for multi-pattern search and of the prefix-function trick in string-periodicity problems. Compared with Boyer–Moore it inspects more characters on natural text but guarantees linear time and needs no alphabet-sized table; compared with Rabin–Karp it avoids hash collisions entirely, at the cost of a table that must be rebuilt for each pattern.",
    complexity: [
      { operation: "preprocessing", bound: "O(m)", note: "one pass over the pattern" },
      { operation: "search", bound: "O(n + m)", note: "the text index never decreases" },
      { operation: "space", bound: "O(m)", note: "one integer per pattern position" },
      { operation: "streaming", bound: "O(1) amortised per character", note: "no rewind, so a block boundary is safe" },
      { operation: "all occurrences", bound: "O(n + m)", note: "after a hit, resume from failure[m−1]" },
    ],
    caveats: [
      "Always inspects every text character at least once — on natural language Boyer–Moore usually inspects fewer.",
      "The failure table depends on the pattern only, so it must be rebuilt when the pattern changes (fine for grep, painful for a huge pattern set — use Aho–Corasick there).",
      "The library's exported `failureFunction` is code-UNIT based; the matcher itself encodes code points in unicode mode. They agree on ASCII.",
      "The page's trace is recomputed over code points and checked against `search()`; the drawn failure table is recomputed with the same rule.",
    ],
    state: "plain",
    tags: ["kmp", "failure function", "lps", "linear time", "streaming"],
  },
  factory: {
    create: () => createPage("knuth-morris-pratt", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in the pangram. The failure table is [0, 0, 0]: "the" has no proper border, so every mismatch restarts cleanly — try setPattern("ababaca") to see a table with real reuse.`,
  },
  methods: matcherMethods(),
  statics: [failureStatic()],
  visualizer: {
    view: "sliding window · alignment trace · failure/LPS table",
    note:
      COMMON_NOTE +
      " The failure table drawn here is recomputed over code points (the matcher's own table is private); the runnable `failureFunction` static above is the library's code-unit version, and the two agree for ASCII patterns.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
