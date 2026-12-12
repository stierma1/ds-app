/**
 * ShiftOr — bit-parallel matching, so the bit word IS the visualization.
 *
 * The page draws one bit per pattern position after every text character, plus the per-symbol mask,
 * showing the shift-or step and the match bit that announces an occurrence.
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

export const shiftOr = defineStructure<MatchPage>({
  meta: {
    id: "shift-or",
    name: "ShiftOr",
    module: "string-search",
    phase: 7,
    family: "Bit-parallel string matcher",
    summary:
      "Keeps the set of pattern prefixes that match a suffix of the text in one machine word; each text character costs one shift, one OR and one mask lookup.",
    useCases:
      "Shift-Or is the fastest thing you can do for a SHORT pattern (up to the machine word, 32 bits here, or 64/128 with wider words): no branching per character, no table bigger than the alphabet, and the inner loop is three instructions. That makes it a favourite in network intrusion detection (Snort-style literal rules over packet payloads), in bioinformatics filters that must scan millions of short motifs, and as the inner kernel of regex engines — Shift-And/Shift-Or is how a literal run inside a regular expression is executed. It also extends naturally to approximate matching with at most k errors, which this class exposes as `approximate(text, k)`. Compared with KMP it is faster per character but capped by the word size and needs one bitmask per alphabet symbol; compared with Boyer–Moore it is far simpler but cannot skip characters, so on long patterns over natural text Boyer–Moore still wins.",
    complexity: [
      { operation: "preprocessing", bound: "O(m + σ·⌈m/32⌉)", note: "one bitmask per symbol" },
      { operation: "search", bound: "O(n·⌈m/32⌉)", note: "one shift/OR per word per character" },
      { operation: "space", bound: "O(σ·⌈m/32⌉)", note: "the mask table dominates" },
      { operation: "approximate(k)", bound: "O(n·m)", note: "wider automaton, one row per edit" },
      { operation: "pattern length limit", bound: "⌈m/32⌉ words", note: "multi-word carry keeps it correct past 32" },
    ],
    caveats: [
      "The classic formulation caps the pattern at the word size; this implementation uses ⌈m/32⌉ words and pays a factor per word.",
      "The mask table is alphabet sized: a unicode alphabet makes preprocessing expensive relative to a short search.",
      "No character skips — every text character is read, so it is linear but not sublinear.",
      "Beware sign bits in JavaScript: the implementation stores words in `Uint32Array` and shifts with `>>> 0`; a plain number would poison the state with negatives.",
    ],
    state: "plain",
    tags: ["shift-or", "shift-and", "bit-parallel", "approximate matching", "intrusion detection"],
  },
  factory: {
    create: () => createPage("shift-or", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in the pangram: three bits, one mask per symbol. After every character the page shows the whole state word, and bit 2 clearing is the match signal.`,
  },
  methods: matcherMethods(),
  visualizer: {
    view: "sliding window · alignment trace · bit-state diagram",
    note:
      COMMON_NOTE +
      " The bit states are REBUILT exactly as the library computes them — same masks, same shift-or with a carry across words — because the state word lives in a private field; the match bits are checked against `search()`.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => [
    ...matcherState(page),
    { label: "words per state", value: String(Math.ceil([...page.pattern].length / 32)), hint: "⌈m/32⌉" },
  ],
});
