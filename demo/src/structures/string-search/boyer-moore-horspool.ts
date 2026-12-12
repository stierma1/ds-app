/**
 * BoyerMooreHorspool — the simplified Boyer–Moore that keeps only one shift table.
 *
 * The page draws the Horspool table and, in the trace's contrast column, what full Boyer–Moore
 * would have shifted at the same mismatch, so the simplification is visible rather than asserted.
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

export const boyerMooreHorspool = defineStructure<MatchPage>({
    meta: {
      id: "boyer-moore-horspool",
      name: "BoyerMooreHorspool",
      module: "string-search",
      phase: 7,
      family: "Simplified right-to-left string matcher",
      summary:
        "Boyer–Moore with the good-suffix table removed: after each window it looks only at the last character and shifts by that symbol's distance from the end of the pattern.",
      useCases:
        "Horspool's variant is the pragmatic default when you want most of Boyer–Moore's speed for a fraction of the code: one table, one shift per alignment, no border computation. It is the matcher inside many `memmem`-style routines and simple log or packet filters, and it is a common teaching step before the full algorithm. On natural-language text it is often as fast as full Boyer–Moore because the last-character rule already produces long skips; where it loses is periodic or adversarial input, where the missing good-suffix rule leaves it O(n·m). Compared with full Boyer–Moore it trades a worst-case guarantee for simplicity and less preprocessing; compared with Sunday's quick search it looks at the window's last character instead of the one after the window, which makes Sunday slightly faster on average and Horspool slightly simpler to reason about.",
      complexity: [
        { operation: "preprocessing", bound: "O(m + σ)", note: "one shift table" },
        { operation: "search, average", bound: "O(n)", note: "long skips on natural text; often near O(n/m)" },
        { operation: "search, worst case", bound: "O(n·m)", note: "no good-suffix rule to rescue periodic input" },
        { operation: "space", bound: "O(m + σ)", note: "a single integer table" },
        { operation: "all occurrences", bound: "O(n·m) worst case", note: "overlapping occurrences may all be reported" },
      ],
      caveats: [
        "Worst case is O(n·m): a text of repeated characters with a pattern like \"baaa\" defeats the last-character rule.",
        "The shift is chosen from the last window character even after a full match, which is correct but not the strongest possible shift.",
        "No good-suffix information means a mismatch's POSITION is ignored — the page's contrast column shows what full Boyer–Moore would have done differently.",
        "The shift table is recomputed on this page; the library's copy is private.",
      ],
      state: "plain",
      tags: ["horspool", "boyer-moore", "string matching", "shift table"],
    },
    factory: {
      create: () => createPage("boyer-moore-horspool", SEED_TEXT, SEED_PATTERN),
      initialState: `Searches for "${SEED_PATTERN}" in the pangram. Compare the shift column with the contrast column: on this text Horspool usually lands on the same jump as full Boyer–Moore.`,
    },
    methods: matcherMethods(),
    visualizer: {
      view: "sliding window · alignment trace · single shift table · full-BM contrast",
      note:
        COMMON_NOTE +
        " Horspool keeps one table keyed by the last window character; the contrast column recomputes the full Boyer–Moore bad-character shift for the same mismatch so you can see what was given up.",
      render: (host, page) => renderMatcherView(host, page),
      dispose: (host) => host.replaceChildren(),
    },
    deriveState: (page): readonly SnapshotField[] => matcherState(page),
  },
);
