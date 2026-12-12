/**
 * ZMatcher — the Z array is the lesson.
 *
 * The page draws the Z array of pattern ␀ text under the combined string, marks the reuse box that
 * produced each value, and highlights the entries ≥ m that announce a match. The runnable
 * `zArray` static is the library's own export.
 */
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  COMMON_NOTE,
  createPage,
  matcherMethods,
  matcherState,
  renderMatcherView,
  zStatic,
} from "./shared.ts";
import type { MatchPage } from "./shared.ts";

const SEED_TEXT = "abracadabra abracadabra";
const SEED_PATTERN = "abra";

export const zMatcher = defineStructure<MatchPage>({
  meta: {
    id: "z-matcher",
    name: "ZMatcher",
    module: "string-search",
    phase: 7,
    family: "Z-box string matcher",
    summary:
      "Concatenates pattern, sentinel and text, computes the Z array of the result, and reports every text position whose Z value reaches the pattern length.",
    useCases:
      "The Z array is the cleanest way to reason about prefix reuse, which makes this matcher a good fit for teaching and for problems that are really about borders: computing string periods, finding all repetitions of a prefix, compressing a string into its shortest period, and matching one pattern against many texts when you already hold the concatenation. In competition programming it is the go-to for \"longest prefix that repeats\" and for pattern matching when KMP's failure table feels indirect. Like KMP it is O(n + m) time and space and never backtracks, but the array it builds is over pattern + sentinel + text, so it allocates O(n) extra integers — KMP does the same work with O(m) memory. Compared with a suffix array it is a one-shot index rather than a reusable one: it answers this pattern against this text and has to be thrown away.",
    complexity: [
      { operation: "preprocessing", bound: "O(m)", note: "Z array of the pattern itself" },
      { operation: "search", bound: "O(n + m)", note: "plus the O(n + m) concatenation" },
      { operation: "space", bound: "O(n + m)", note: "the combined array and its Z values" },
      { operation: "all occurrences", bound: "O(n + m)", note: "every entry ≥ m in one pass" },
      { operation: "longest prefix repeat", bound: "O(n)", note: "max Z value over the string" },
    ],
    caveats: [
      "Allocates O(n) extra space per search — worse than KMP when the text is huge and the pattern small.",
      "Needs a sentinel that cannot occur in the text; this page picks the first free control character, and the library uses an internal −2 symbol id instead.",
      "Every text character is inspected; no sublinear skipping like Boyer–Moore.",
      "The exported `zArray` static is code-UNIT based, whereas the matcher encodes code points in unicode mode; they agree on ASCII, and the drawn table is recomputed over code points.",
    ],
    state: "plain",
    tags: ["z algorithm", "z box", "prefix function", "string matching", "periodicity"],
  },
  factory: {
    create: () => createPage("z-matcher", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in "abracadabra abracadabra". The Z array of the combined string shows a box copied forward from the first "abra", and the two text positions where z ≥ 4 are the matches.`,
  },
  methods: matcherMethods(),
  statics: [zStatic()],
  visualizer: {
    view: "sliding window · alignment trace · Z array with reuse boxes",
    note:
      COMMON_NOTE +
      " The Z table is recomputed over code points with the library's Z-box rule (the matcher's own table is private); the runnable `zArray` static is the library's code-unit export. The combined string uses a control-character sentinel chosen to be absent from the text.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
