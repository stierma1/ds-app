/**
 * Sunday — quick search: the shift comes from the character AFTER the window.
 *
 * The page draws the Sunday table and names the next character in every step's rule, which is the
 * whole idea; it also hosts the module's `indexOf` static, since "just give me the first position"
 * is what Sunday is usually used for.
 */
import { indexOf } from "@ds/string-search/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField, StaticMethodDescriptor } from "../../registry/types.ts";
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

const indexOfStatic: StaticMethodDescriptor = {
  name: "indexOf",
  signature: "indexOf(text: string, pattern: string, from?: number): number",
  doc: "Module export: first occurrence, or -1. Short patterns use the native search; longer ones fall back to KMP so the worst case stays linear.",
  params: [
    { name: "text", type: "string", required: true, kind: "string" },
    { name: "pattern", type: "string", required: true, kind: "string" },
    { name: "from", type: "integer", required: false, kind: "integer", placeholder: "0" },
  ],
  invoke: (args) => indexOf(String(args[0]), String(args[1]), args[2] as number | undefined),
  resultKind: "number",
  formatResult: (value) => (value === -1 ? "-1 (no occurrence)" : String(value)),
};

export const sunday = defineStructure<MatchPage>({
  meta: {
    id: "sunday",
    name: "Sunday",
    module: "string-search",
    phase: 7,
    family: "Quick-search string matcher",
    summary:
      "A Boyer–Moore descendant that compares the window right to left but chooses the next alignment from the character immediately after the window — the first character the scan has not looked at yet.",
    useCases:
      "Sunday's quick search is what you write when you want one table, a trivial loop, and better average skips than Horspool: because the shift is keyed by the character beyond the window, an absent character moves the window past it in a single step, and on English prose the average shift is close to the theoretical maximum. It shows up in editor search-as-you-type, small grep-like utilities, and embedded string libraries where code size matters. The trade-off is the familiar one for the family: O(n·m) worst case on periodic or adversarial input, and a shift table sized by the alphabet. Compared with Horspool it usually inspects fewer windows (the looked-at character is new information rather than one already compared); compared with full Boyer–Moore it drops the good-suffix rule and the linear worst-case guarantee, keeping only the bad-character idea in its cheapest form.",
    complexity: [
      { operation: "preprocessing", bound: "O(m + σ)", note: "one shift table keyed by any character" },
      { operation: "search, average", bound: "O(n)", note: "typically the best average shift of the simple family" },
      { operation: "search, worst case", bound: "O(n·m)", note: "periodic text defeats every last-character rule" },
      { operation: "space", bound: "O(m + σ)", note: "a single table" },
      { operation: "first occurrence", bound: "O(n) average", note: "stops at the first hit, so `first()` is cheaper than `search()`" },
    ],
    caveats: [
      "Reads one character past the window, so the last window of the text cannot shift and the scan simply stops there.",
      "Worst case O(n·m); no good-suffix safety net.",
      "Absent characters shift m + 1, not m — an off-by-one in the table silently drops matches at the end of the text.",
      "Positions are code-point offsets; the table is recomputed on this page because the library's is private.",
    ],
    state: "plain",
    tags: ["sunday", "quick search", "string matching", "shift table"],
  },
  factory: {
    create: () => createPage("sunday", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in the pangram. Every shift is explained by the character just past the window — often a space, which is why the window jumps a long way.`,
  },
  methods: matcherMethods(),
  statics: [indexOfStatic],
  visualizer: {
    view: "sliding window · alignment trace · Sunday shift table",
    note:
      COMMON_NOTE +
      " Sunday's rule looks one character past the window; the trace names that character and the shift it produced, and the table section lists the shift for every symbol in the text.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
