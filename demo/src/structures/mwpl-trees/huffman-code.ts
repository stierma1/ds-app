/**
 * HuffmanCode — a static, optimal prefix code over a fixed frequency table.
 *
 * The page is the centrepiece of this module: the code tree rebuilt from `codes()`, the code table,
 * a live encode/decode trace, and the comparison against a fixed-length code.
 */
import { HuffmanCode } from "@ds/mwpl-trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  DEFAULT_FREQUENCIES,
  bits,
  codeMethods,
  codeStats,
  frequenciesOf,
  fromFrequenciesStatic,
  percent,
  renderCodePage,
  rememberFrequencies,
} from "./code-shared.ts";

export const huffmanCode = defineStructure<HuffmanCode<string>>({
  meta: {
    id: "huffman-code",
    name: "HuffmanCode",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (static, optimal)",
    state: "plain",
    summary:
      "A static Huffman code built from an explicit symbol → frequency table, minimizing the weighted path length Σ frequency · code length over every prefix-free code for that alphabet.",
    useCases:
      "Huffman coding is the default when you have a stable symbol distribution and want a prefix-free code that is provably optimal for it: text, log fields, image residuals, or any stream whose frequencies you can measure once and reuse. Its whole value is the weighted path length — frequent symbols get short words and the table plus tree are usually far smaller than the entropy gap to a fixed-width code, which is why it sits inside DEFLATE, JPEG and most container formats. Compared with an adaptive Huffman code, the static table must be transmitted or agreed on up front, but the encoder and decoder are simple, the code is optimal, and decode is a straight trie walk with no model updates. Compared with arithmetic or range coding, Huffman is restricted to whole-bit codewords and therefore leaves a fraction of a bit per symbol on the table, but it is dramatically simpler to implement, validate and debug. Reach for the length-limited variant instead when the decoder's table or hardware window cannot afford the long tail of codewords; reach for Hu–Tucker when symbols must stay in alphabetical order.",
    complexity: [
      { operation: "build (from frequencies)", bound: "O(n log n)", note: "binary heap merge; O(n) with the two-queue method when the weights are presorted" },
      { operation: "codes()", bound: "O(n + Σℓ)", note: "copies the table; Σℓ is the total length of the codewords" },
      { operation: "encode", bound: "O(ℓ) per symbol", note: "concatenates codewords with no separators" },
      { operation: "decode", bound: "O(bits)", note: "one trie step per bit" },
      { operation: "weightedPathLength", bound: "O(1)", note: "recorded at construction: Σ frequency · length" },
      { operation: "isPrefixFree / validate", bound: "O(n log n)", note: "sorts the codewords and checks neighbours" },
    ],
    caveats: [
      "The code is only valid for the alphabet it was built from: encode() throws RangeError for any other symbol, and decode() cannot produce one.",
      "Frequencies must be positive finite numbers; a zero or negative weight throws RangeError.",
      "Codes are assigned canonically by length and symbol position, so equally long codewords may differ from the exact merge order of the Huffman tree while the lengths (and therefore the cost) are identical.",
      "A single-symbol alphabet receives the one-bit code `0`, and decode() consumes complete bit strings only — a truncated suffix throws RangeError.",
      "This is a codec, not a Container: there is no size/toArray/iterator, and the adapter marks the state panel as non-container.",
    ],
    tags: ["prefix code", "huffman", "compression", "entropy coding", "optimal", "static"],
  },

  factory: {
    create: () => {
      const code = new HuffmanCode<string>(DEFAULT_FREQUENCIES);
      rememberFrequencies(code, DEFAULT_FREQUENCIES);
      return code;
    },
    initialState:
      "Built from a twenty-letter English-ish frequency table (e 127 … b 15; total 975). Huffman lengths 3..6, Σf·ℓ = 3992 bits versus 4875 for a 5-bit fixed code. Edit the table with fromFrequencies to see a different tree.",
  },

  methods: codeMethods<HuffmanCode<string>>(),
  statics: [
    fromFrequenciesStatic(
      "HuffmanCode<S>",
      (frequencies) => HuffmanCode.fromFrequencies<string>(frequencies),
      "Build a Huffman code from a JSON frequency table. The result panel prints the new table and its cost; the page keeps the seeded instance because a prefix code exposes no toArray().",
    ),
  ],

  visualizer: {
    view: "Code tree + table + compression",
    note:
      "The tree is reconstructed from codes(): the codewords are inserted into a trie, which is exactly the trie decode() walks — not an approximation of the merge order. Leaves are labelled symbol·frequency, internal nodes show the summed weight, and the small digit above a node is the bit on the edge from its parent.",
    render(host, code) {
      const weights = frequenciesOf(code);
      const stats = codeStats(code, weights);
      renderCodePage(host, code, {
        weights,
        weightLabel: "frequency",
        tableCaption: stats.weightKnown
          ? `Σ f·ℓ = ${bits(stats.weightedPathLength)} bits over ${stats.totalWeight} observations (${stats.averageLength.toFixed(3)} bits/symbol) vs a ${stats.fixedBits}-bit fixed-length code at ${stats.fixedCost} bits — ${percent(stats.ratio)} fewer`
          : "weighted path length Σ f·ℓ = " + bits(stats.weightedPathLength) + " bits",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (code) => {
    const weights = frequenciesOf(code);
    const stats = codeStats(code, weights);
    return [
      { label: "symbols", value: String(stats.symbols), hint: "the alphabet is fixed at construction" },
      {
        label: "weightedPathLength",
        value: `${bits(stats.weightedPathLength)} bits`,
        hint: "Σ frequency(symbol) · length(code(symbol))",
      },
      {
        label: "bits / symbol",
        value: stats.weightKnown && stats.totalWeight > 0 ? stats.averageLength.toFixed(3) : "—",
        hint: "weighted average codeword length",
      },
      {
        label: "fixed-length baseline",
        value: `${stats.fixedBits} bits/symbol`,
        hint: `ceil(log2 ${stats.symbols}) — the code that ignores frequencies`,
      },
      {
        label: "compression",
        value: stats.fixedCost > 0 ? percent(stats.ratio) : "—",
        hint: "fraction of bits saved against the fixed-length baseline",
      },
      {
        label: "code lengths",
        value: stats.symbols === 0 ? "—" : `${stats.minLength}..${stats.maxLength}`,
        hint: "shortest and longest codeword",
      },
      { label: "prefix-free", value: String(code.isPrefixFree()) },
      {
        label: "optimality",
        value: "minimal Σf·ℓ for this alphabet",
        hint: "Huffman's optimality theorem; no prefix-free code over this table is cheaper",
      },
    ];
  },
});
