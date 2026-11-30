/**
 * AhoCorasick — multi-pattern automaton (NOT a trie).
 *
 * Visualization: the automaton with its failure links (dashed), plus match highlighting on the
 * last searched text, because failure links and overlap handling are the whole teaching point.
 */
import { AhoCorasick } from "@ds/tries/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  SnapshotField,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import { renderGraph, renderGrid, renderSequence } from "../../viz/index.ts";
import type { GraphEdgeSpec, GraphNodeSpec, SequenceCellInput } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import type { VizSection } from "./sections.ts";
import { automaton } from "./shapes.ts";
import type { Automaton } from "./shapes.ts";

const SEED_PATTERNS: readonly string[] = ["he", "she", "his", "hers"];
const SEED_TEXT = "ushers";

interface StoredMatch {
  start: number;
  end: number;
  value: unknown;
}

const lastSearches = new WeakMap<object, { text: string; matches: StoredMatch[] }>();

const NOTE =
  "Top: the real automaton read from the instance's private `root`. Solid arrows are goto transitions (one per pattern character); dashed arrows are failure links, computed breadth-first by build() — following one is what lets a single left-to-right scan report overlapping matches. Bottom: the last searched text, one cell per code unit, with every character covered by at least one match highlighted. Aho–Corasick is NOT a Trie: it has add/build/search, no get/has/delete, and search() throws UnsupportedError until build() has run.";

const patternParam: ParamDescriptor = {
  name: "pattern",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "she",
  description: "Pattern to add. Adding one invalidates the built automaton until build() runs again.",
};

const valueParam: ParamDescriptor = {
  name: "value",
  type: "V",
  required: true,
  kind: "value",
  placeholder: "she",
  description: "Payload reported with every occurrence (JSON parsed; plain text stays a string).",
};

const textParam: ParamDescriptor = {
  name: "text",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "ushers",
  description: "Text to scan once for every stored pattern, including overlaps.",
};

const methods: readonly MethodDescriptor<AhoCorasick<string>>[] = [
  {
    name: "add",
    signature: "add(pattern: string, value: V): this",
    doc: "Add one pattern to the goto trie; it invalidates a previously built automaton.",
    params: [patternParam, valueParam],
    invoke: (automatonIndex, args) => {
      const pattern = arg<string>(args, 0, "pattern");
      const value = arg<string>(args, 1, "value");
      lastSearches.delete(automatonIndex as object);
      return automatonIndex.add(pattern, value);
    },
    resultKind: "this",
    mutates: true,
    note: "After add(), call build() again before search() — the failure links are stale.",
  },
  {
    name: "build",
    signature: "build(): void",
    doc: "Compute the failure and output links breadth-first; idempotent and required before search().",
    invoke: (automatonIndex) => {
      lastSearches.delete(automatonIndex as object);
      return automatonIndex.build();
    },
    resultKind: "custom",
    formatResult: () => "built   // failure + output links computed breadth-first",
    mutates: true,
  },
  {
    name: "search",
    signature: "search(text: string): Array<{ start: number; end: number; value: V }>",
    doc: "Scan the text once and report every occurrence, overlaps included, sorted by start then pattern length.",
    params: [textParam],
    invoke: (automatonIndex, args) => {
      const text = arg<string>(args, 0, "text");
      const matches = automatonIndex.search(text);
      lastSearches.set(automatonIndex, {
        text,
        matches: matches.map((match) => ({
          start: match.start,
          end: match.end,
          value: match.value,
        })),
      });
      return matches;
    },
    resultKind: "custom",
    formatResult: (value) => {
      const matches = value as Array<{ start: number; end: number; value: unknown }>;
      if (matches.length === 0) return "no matches";
      return `${matches.length} match(es), all occurrences including overlaps:\n${matches
        .map((match) => `  [${match.start}, ${match.end})  value ${JSON.stringify(match.value)}`)
        .join("\n")}`;
    },
    note: "Throws UnsupportedError when the automaton has not been built.",
  },
  {
    name: "isEmpty",
    signature: "isEmpty(): boolean",
    doc: "True when no pattern has been added.",
    invoke: (automatonIndex) => automatonIndex.isEmpty(),
    resultKind: "boolean",
  },
  {
    name: "clear",
    signature: "clear(): void",
    doc: "Drop every pattern and every automaton link.",
    invoke: (automatonIndex) => {
      lastSearches.delete(automatonIndex as object);
      return automatonIndex.clear();
    },
    resultKind: "void",
    mutates: true,
  },
  {
    name: "toArray",
    signature: "toArray(): Array<[string, V]>",
    doc: "Patterns in lexicographic order with insertion order breaking ties.",
    invoke: (automatonIndex) => automatonIndex.toArray(),
    resultKind: "entries",
  },
  {
    name: "serialize",
    signature: "serialize(): string",
    doc: "Versioned JSON record of the patterns in insertion order (the automaton is rebuilt on load).",
    invoke: (automatonIndex) => automatonIndex.serialize(),
    resultKind: "string",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Check every goto edge, failure link and output link; once built, verify each link against the BFS rule.",
    invoke: (automatonIndex) => automatonIndex.validate(),
  },
  {
    name: "[Symbol.iterator]()",
    signature: "[Symbol.iterator](): IterableIterator<[string, V]>",
    doc: "Iterate the patterns in lexicographic order.",
    invoke: (automatonIndex) => automatonIndex[Symbol.iterator](),
    resultKind: "iterator",
    note: "Snapshot iterator; mutating the automaton mid-iteration throws ConcurrentModificationError.",
  },
];

const statics: readonly StaticMethodDescriptor[] = [
  {
    name: "new AhoCorasick({ alphabet, caseSensitive })",
    signature:
      'new AhoCorasick<V>(options?: { alphabet?: "binary" | "ascii" | "unicode"; caseSensitive?: boolean })',
    doc: "Construct an empty automaton with an explicit alphabet and case rule, replacing the live instance.",
    params: [
      {
        name: "alphabet",
        type: '"binary" | "ascii" | "unicode"',
        required: false,
        kind: "enum",
        default: "unicode",
        choices: [
          { label: "unicode (default)", value: "unicode" },
          { label: "ascii", value: "ascii" },
          { label: "binary ('0' / '1' only)", value: "binary" },
        ],
        description: "Patterns and searched text outside the alphabet throw RangeError.",
      },
      {
        name: "caseSensitive",
        type: "boolean",
        required: false,
        kind: "boolean",
        default: "true",
        description: "When unchecked, patterns and text are case-folded one code point at a time.",
      },
    ],
    invoke: (args) =>
      new AhoCorasick<string>({
        alphabet: optArg<string>(args, 0) as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: optArg<boolean>(args, 1),
      }),
    returnsInstance: true,
  },
  {
    name: "deserialize",
    signature: "static AhoCorasick.deserialize<V>(json: unknown, options?): AhoCorasick<V>",
    doc: "Rebuild an automaton from serialize() output; deserialization re-adds every pattern and calls build().",
    params: [
      {
        name: "json",
        type: "string | object",
        required: true,
        kind: "json",
        placeholder: '{"type":"AhoCorasick","version":1,"entries":[["he","he"]]}',
        description: "Serialized record, as a JSON string or an already-parsed object.",
      },
    ],
    invoke: (args) => AhoCorasick.deserialize<string>(arg(args, 0, "json")),
    returnsInstance: true,
  },
];

/** Character-cell strip with match coverage. */
function matchCells(text: string, matches: readonly StoredMatch[]): SequenceCellInput[] {
  const covered = new Array<number>(text.length).fill(0);
  for (const match of matches) {
    for (let index = Math.max(0, match.start); index < Math.min(text.length, match.end); index += 1) {
      covered[index] = (covered[index] ?? 0) + 1;
    }
  }
  return text.split("").map((char, index) => ({
    label: char === " " ? "␠" : char,
    sub: covered[index] ? String(covered[index]) : undefined,
    tone: covered[index] ? ("hot" as const) : ("dim" as const),
    title: covered[index] ? `${char} in ${covered[index]} match(es)` : char,
  }));
}

export const ahoCorasick = defineStructure<AhoCorasick<string>>({
  meta: {
    id: "aho-corasick",
    name: "AhoCorasick",
    module: "tries",
    phase: 5,
    family: "Multi-pattern automaton",
    summary:
      "Aho–Corasick multi-pattern matcher: a trie of patterns augmented with failure links, so one left-to-right pass over a text reports every occurrence of every pattern, overlaps included.",
    useCases:
      "Reach for Aho–Corasick whenever several patterns must be found in the same text and the text is long: keyword highlighting in an editor, log filtering, intrusion-detection signatures, spam and malware rules, bioinformatics motif scanning, and content moderation. Running k separate substring searches costs O(n·k) or k passes; the automaton scans once in O(n + occurrences) no matter how many patterns are loaded, because a failure link recovers the longest suffix that is also a prefix instead of restarting. Compared with a single-pattern matcher such as KMP, it pays a one-off build cost proportional to the total pattern length and memory for the failure links, which is why it is aimed at a fixed rule set reused across many documents. It is not a dictionary: it stores no values keyed by text, so use a trie when you need get/keys/prefix queries. Add all patterns, call build() once, then search as many texts as you like.",
    complexity: [
      { operation: "add", bound: "O(m)", note: "m = pattern length; invalidates the built automaton" },
      { operation: "build", bound: "O(total pattern length × σ)", note: "BFS over the trie to compute failure and output links; σ = alphabet" },
      { operation: "search", bound: "O(n + occ)", note: "n = text length, occ = reported matches; overlaps included" },
      { operation: "space", bound: "O(total pattern length)", note: "one node per pattern character plus links" },
      { operation: "validate", bound: "O(nodes)", note: "re-checks every goto, failure and output link" },
      { operation: "single-pattern baseline", bound: "O(n·k)", note: "k separate scans, for comparison" },
    ],
    caveats: [
      "NOT a Trie: there is no get/has/delete/keys/longestPrefix — the surface is add/build/search plus the Container basics.",
      "search() throws UnsupportedError until build() has run, and add() invalidates a built automaton.",
      "Matches are sorted by start position, then by pattern length, then by insertion order.",
      "Overlapping matches are reported; the character strip highlights every character covered by at least one match.",
      "Patterns and text are validated against the alphabet, so binary/ascii modes reject other characters.",
    ],
    tags: ["aho-corasick", "multi-pattern", "string matching", "automaton", "failure links"],
  },

  factory: {
    create: () => {
      const automatonIndex = new AhoCorasick<string>();
      for (const pattern of SEED_PATTERNS) automatonIndex.add(pattern, pattern);
      automatonIndex.build();
      return automatonIndex;
    },
    initialState:
      `Patterns he, she, his, hers — already built. Search "${SEED_TEXT}" to see four characters of overlap handling: she / he / hers all fire.`,
  },

  methods,

  statics,

  visualizer: {
    view: "Automaton + failure links + match strip",
    note: NOTE,
    render(host, automatonIndex, ctx) {
      const auto: Automaton | null = automaton(automatonIndex);
      const search = lastSearches.get(automatonIndex as object);
      const built = auto?.built ?? false;
      const matchedPatterns = new Set<string>();
      if (search) {
        for (const match of search.matches) {
          const entry = automatonIndex.toArray().find(([, value]) => value === match.value);
          if (entry) matchedPatterns.add(entry[0]);
        }
      }

      const sections: VizSection[] = [];
      if (!auto) {
        sections.push({
          id: "fallback",
          title: "Automaton nodes unavailable — showing the pattern set and the last search only",
          render: (section: HTMLElement) =>
            renderGrid(
              section,
              automatonIndex.toArray().map(([pattern, value]) => [pattern, String(value)]),
              { headers: ["pattern", "value"], emptyLabel: "no patterns" },
            ),
        });
      } else {
        const nodes: GraphNodeSpec[] = auto.states.map((state) => ({
          id: state.id,
          label: state.label,
          tone: state.outputs.some((pattern) => matchedPatterns.has(pattern)) ? "hot" : "normal",
        }));
        const edges: GraphEdgeSpec[] = [
          ...auto.goto.map((edge) => ({ from: edge.from, to: edge.to, label: edge.label, directed: true })),
          ...auto.failures.map((edge) => ({ from: edge.from, to: edge.to, dashed: true, directed: true })),
        ];
        sections.push({
          id: "automaton",
          title: `goto trie: ${auto.states.length} state(s), ${auto.goto.length} transition(s) · failure links: ${built ? auto.failures.length : "not built"}`,
          render: (section: HTMLElement) =>
            renderGraph(section, nodes, edges, {
              directed: true,
              layout: "force",
              seed: ctx.seed,
              height: 460,
              caption: built
                ? "solid = goto (pattern characters), dashed = failure links (computed by build()); hot states emitted a match"
                : "not built — call build() to compute the dashed failure links",
            }),
        });
      }

      sections.push({
        id: "text",
        title: search
          ? `searched text "${search.text}" · ${search.matches.length} match(es)`
          : "searched text — run search(text) to highlight matches",
        render: (section: HTMLElement) =>
          search
            ? renderSequence(section, matchCells(search.text, search.matches), {
                indices: true,
                maxCells: 80,
                caption:
                  "one cell per code unit; hot cells are covered by at least one match (the small number counts overlaps)",
                emptyLabel: "empty text",
              })
            : renderSequence(section, [], { emptyLabel: "no search yet" }),
      });

      sections.push({
        id: "matches",
        title: `matches${search ? ` (${search.matches.length})` : ""}`,
        render: (section: HTMLElement) =>
          renderGrid(
            section,
            (search?.matches ?? []).map((match, index) => [
              index,
              String(match.value),
              match.start,
              match.end,
              match.end - match.start,
            ]),
            {
              headers: ["#", "value", "start", "end (exclusive)", "length"],
              caption: "sorted by start, then pattern length, then insertion order — overlaps are kept",
              maxRows: 40,
              emptyLabel: "no matches yet",
            },
          ),
      });

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (automatonIndex): readonly SnapshotField[] => {
    const auto = automaton(automatonIndex);
    const search = lastSearches.get(automatonIndex as object);
    const entries = automatonIndex.toArray();
    const total = entries.reduce((sum, [pattern]) => sum + pattern.length, 0);
    return [
      { label: "patterns", value: String(automatonIndex.size), hint: "add() count, duplicates included" },
      { label: "automaton states", value: auto ? String(auto.states.length) : "—", hint: "trie nodes over all patterns" },
      { label: "failure links", value: auto ? (auto.built ? String(auto.failures.length) : "not built") : "—", hint: "dashed edges; computed by build()" },
      { label: "built", value: auto ? String(auto.built) : "—", hint: "search() throws UnsupportedError until this is true" },
      { label: "total pattern chars", value: String(total) },
      { label: "alphabet", value: automatonIndex.alphabet },
      { label: "case", value: automatonIndex.caseSensitive ? "sensitive" : "folded" },
      {
        label: "last search",
        value: search ? `"${search.text}" → ${search.matches.length} match(es)` : "—",
        hint: "the scan that is highlighted above",
      },
    ];
  },
});
