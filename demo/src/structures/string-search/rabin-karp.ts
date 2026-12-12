/**
 * RabinKarp — the rolling hash is the lesson.
 *
 * Every window's hash, the multiplicative roll, and the verify-after-hit step are drawn; the
 * page also counts hash hits versus real matches so a spurious collision would be visible.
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

export const rabinKarp = defineStructure<MatchPage>({
  meta: {
    id: "rabin-karp",
    name: "RabinKarp",
    module: "string-search",
    phase: 7,
    family: "Rolling-hash string matcher",
    summary:
      "Hashes the pattern, rolls a polynomial hash across the text one character at a time, and verifies every hash hit symbol by symbol — so a collision costs time but never correctness.",
    useCases:
      "Rabin–Karp's value is not single-pattern search but everything that composes with a hash: multi-pattern search with one text pass per distinct pattern length (plagiarism and duplicate-detection pipelines hash every k-gram once and bucket them), two-dimensional matching by hashing rows and then columns, and longest-common-substring / rsync-style delta synchronisation, where a rolling hash over a sliding block is the entire algorithm. Reach for it when the pattern set is large and the alphabet small, or when the data is naturally a stream of fixed-size windows. Compared with KMP it gives up the worst-case guarantee (adversarial input can force a collision on every window, and the expected bound assumes a random hash), and compared with Aho–Corasick it does less per pattern but handles variable-length patterns without an automaton. For one literal pattern on a modest text, Boyer–Moore is usually faster and has no probabilistic caveat.",
    complexity: [
      { operation: "preprocessing", bound: "O(m)", note: "pattern hash and the base^(m−1) multiplier" },
      { operation: "search, expected", bound: "O(n + m)", note: "O(1) per window, verification only on hits" },
      { operation: "search, worst case", bound: "O(n·m)", note: "every window a hit and a failed verification" },
      { operation: "space", bound: "O(1)", note: "beyond the pattern; two 32-bit words" },
      { operation: "multi-pattern", bound: "O(n·P + Σm)", note: "static `multi`; P = number of distinct pattern lengths" },
    ],
    caveats: [
      "Hashing mod 2^32 is not collision free: an adversary who knows the base can force verification on every window, degrading to O(n·m).",
      "The guarantee is expected, not worst-case; use KMP or Two-Way when the input is hostile.",
      "The absolute hash values on this page are recomputed over code points, while the library hashes its internal symbol ids — the hits, misses and matches are the same events, the integers are not.",
      "Multiplication is exact 32-bit via `Math.imul`; the demo keeps that arithmetic so the rolling step really is the library's.",
    ],
    state: "plain",
    tags: ["rabin-karp", "rolling hash", "multi-pattern", "fingerprint", "plagiarism"],
  },
  factory: {
    create: () => createPage("rabin-karp", SEED_TEXT, SEED_PATTERN),
    initialState: `Searches for "${SEED_PATTERN}" in the pangram. Watch the hash roll by one character per step and verification run only on the two windows that hit.`,
  },
  methods: matcherMethods(),
  visualizer: {
    view: "sliding window · alignment trace · rolling-hash table",
    note:
      COMMON_NOTE +
      " The rolling hash is REBUILT with the library's arithmetic (base 257, mod 2^32, +1 bias) but over code points instead of the library's private symbol ids, so the integers differ while every hit, miss and match is the same event; `hashHits` and `collisions` in the State panel are counted from this rebuild.",
    render: (host, page) => renderMatcherView(host, page),
    dispose: (host) => host.replaceChildren(),
  },
  deriveState: (page): readonly SnapshotField[] => matcherState(page),
});
