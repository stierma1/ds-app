/**
 * DoubleArrayTrie — the trie stored as `base` / `check` integer arrays.
 *
 * Visualization: the memory layout itself. This is the one trie whose "picture" is a table: a
 * transition on symbol `s` from state `q` exists exactly when `check[base[q] + s] === q`.
 */
import { DoubleArrayTrie } from "@ds/tries/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import { renderSections } from "./sections.ts";
import { doubleArray, queryOf } from "./shapes.ts";
import type { DoubleArrayList } from "./shapes.ts";
import {
  renderContentFallback,
  SEED_WORDS,
  seedValue,
  trieMethods,
  trieState,
  trieStatics,
} from "./shared.ts";

const NOTE =
  "There are no node objects here: this table IS the trie. A transition on symbol s from state q lands on base[q] + s, and it is valid only when check[base[q] + s] === q — that single equality replaces a pointer. `check = -1` marks a free slot, `check = -2` is the root, and the free list recycles deleted states. The highlight follows the last key through the arrays; relocation of a conflicting child block shows up as rows moving between renders.";

function incomingSymbol(list: DoubleArrayList, state: number): string {
  const parent = list.check[state];
  if (parent === undefined || parent < 0) return parent === -2 ? "—" : "";
  const base = list.base[parent];
  if (base === undefined || base < 0) return "?";
  const symbol = state - base;
  return list.chars[symbol] ?? "?";
}

/** States visited by walking one key through base/check. */
function pathStates(list: DoubleArrayList, key: string): number[] {
  const states = [0];
  let state = 0;
  for (const char of key) {
    const symbol = list.symbols.get(char);
    if (symbol === undefined) break;
    const base = list.base[state];
    if (base === undefined || base < 0) break;
    const next = base + symbol;
    if (list.check[next] !== state) break;
    state = next;
    states.push(state);
  }
  return states;
}

export const doubleArrayTrie = defineStructure<DoubleArrayTrie<number>>({
  meta: {
    id: "double-array-trie",
    name: "DoubleArrayTrie",
    module: "tries",
    phase: 5,
    family: "Array-compacted trie",
    summary:
      "Trie encoded in two parallel integer arrays: `base` holds the offset of a state's child block and `check` records which state owns each slot, so a transition is one array addition and one equality test.",
    useCases:
      "Choose a double-array trie when the dictionary is large and read-mostly: text segmentation, morphological analysis, keyword spotting, and static lookup tables shipped with an application. Because transitions are `base[q] + symbol` with a `check` guard, a lookup is a few random array reads with no pointer chasing, no per-node objects and no hash computation — this is why the technique powers production Japanese and Chinese segmenters. The trade-off is that the layout is an offline optimisation problem: insertion must find a free region that fits a whole child block and relocate blocks when it cannot, so building is expensive and incremental updates are the hard part. Compared with a hash map it keeps prefix and ordered semantics; compared with a standard trie it is far more compact and faster, but far harder to mutate. Build it once, then query it millions of times.",
    complexity: [
      { operation: "get / has", bound: "O(m)", note: "one base/check test per character" },
      { operation: "set", bound: "O(m + σ) amortized", note: "may relocate a whole child block" },
      { operation: "delete", bound: "O(m + σ) amortized", note: "freed states return to the free list" },
      { operation: "keys / values / entries (prefix)", bound: "O(m + k)", note: "k = matching entries" },
      { operation: "longestPrefix", bound: "O(m)" },
      { operation: "space", bound: "O(states + σ)", note: "two int32 arrays, one per state; σ is the compacted alphabet" },
      { operation: "build", bound: "O(M + k · σ) amortized", note: "M = total key length, k = keys; relocations make construction the expensive phase" },
    ],
    caveats: [
      "The arrays are the structure — there is no node object to inspect, which is exactly why the table is shown.",
      "Insertion relocates child blocks to resolve collisions, so state indices are not stable across edits.",
      "Deletion only frees states that have no children and no value; the free list is reused, so indices drift.",
      "The alphabet is compacted to the distinct characters actually inserted, which keeps the arrays small.",
      "Keys are strings only; the alphabet hint is enforced on keys and prefixes.",
    ],
    tags: ["double array trie", "compact dictionary", "base check", "text segmentation", "static index"],
  },

  factory: {
    create: () => {
      const trie = new DoubleArrayTrie<number>();
      for (const word of SEED_WORDS) trie.set(word, seedValue(word));
      return trie;
    },
    initialState:
      "Seeded with car, cart, cat, card, dog, do. The grid is the real base/check layout: read a row as `on symbol s from this state, go to base + s if check there points back`.",
  },

  methods: trieMethods<DoubleArrayTrie<number>>(),

  statics: trieStatics<DoubleArrayTrie<number>>({
    label: "DoubleArrayTrie",
    create: (options) =>
      new DoubleArrayTrie<number>({
        alphabet: options.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options.caseSensitive,
      }),
    deserialize: (json, options) =>
      DoubleArrayTrie.deserialize<number>(json, {
        alphabet: options?.alphabet as "unicode" | "ascii" | "binary" | undefined,
        caseSensitive: options?.caseSensitive,
      }),
  }),

  visualizer: {
    view: "base[] / check[] memory layout",
    note: NOTE,
    render(host, trie) {
      const list = doubleArray(trie);
      if (!list) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Array layout unavailable — content-only view (this is NOT the memory layout)",
            render: (section) =>
              renderContentFallback(section, trie.toArray(), "ordered entries — no array access"),
          },
        ]);
        return;
      }
      const query = queryOf(trie);
      const path = query.kind === "exact" ? pathStates(list, query.text) : [];
      const pathSet = new Set(path);
      const rows = list.base.map((base, index) => {
        const parent = list.check[index] ?? -1;
        const status =
          parent === -2 ? "root" : parent === -1 ? "free" : list.terminal[index] ? "value" : "used";
        return [
          index,
          incomingSymbol(list, index) || "∅",
          base,
          parent === -2 ? "root" : parent,
          list.terminal[index] ? "T" : "",
          status,
        ];
      });
      const symbolRows = [...list.symbols.entries()].map(([char, id]) => [id, char]);
      renderSections(host, [
        {
          id: "arrays",
          title: `base[] / check[] · ${list.base.length} slot(s) · ${list.freeList.length} free · transition = base[q] + s, valid when check[base[q] + s] === q`,
          render: (section) =>
            renderGrid(section, rows, {
              headers: ["state", "symbol", "base[state]", "check[state]", "terminal", "status"],
              highlightRows: path.filter((state) => state !== 0),
              caption:
                path.length > 1
                  ? `highlight: the states walked for "${query.kind === "exact" ? query.text : ""}" — each row is one array addition plus the check guard`
                  : "run get / set / delete to highlight the states a key walks through",
              maxRows: 48,
              emptyLabel: "empty trie (root only)",
            }),
        },
        {
          id: "symbols",
          title: `Compacted alphabet (${list.chars.length - 1} symbol(s)) · free list [${list.freeList.join(", ")}]`,
          render: (section) =>
            renderGrid(section, symbolRows, {
              headers: ["symbol id", "character"],
              caption:
                "The alphabet is compacted to the distinct characters actually inserted; s in base[q] + s is one of these ids.",
              maxRows: 40,
              emptyLabel: "no symbols yet",
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (trie): readonly SnapshotField[] => {
    const list = doubleArray(trie);
    const slots = list ? list.base.length : 0;
    const free = list ? list.freeList.length : 0;
    return trieState(trie, {
      nodes: list ? slots - free : undefined,
      extra: [
        { label: "array slots", value: list ? String(slots) : "—", hint: "base[] and check[] are the same length" },
        { label: "free slots", value: list ? String(free) : "—", hint: "recycled through the free list" },
        {
          label: "alphabet",
          value: list ? `${Math.max(0, list.chars.length - 1)} symbol(s)` : "—",
          hint: "distinct characters actually inserted, not the declared alphabet",
        },
        { label: "load", value: list && slots > 0 ? `${Math.round(((slots - free) / slots) * 100)}%` : "—", hint: "used slots / total slots" },
      ],
    });
  },
});
