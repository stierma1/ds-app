/**
 * HuTuckerCode — the optimal *alphabetic* prefix code, built with the Garsia–Wachs construction.
 *
 * The extra teaching point over Huffman: the input map's order is the required alphabetical order,
 * and the resulting codewords sort in exactly that order, so the tree's leaves read left to right in
 * alphabetic order.
 */
import { HuffmanCode, HuTuckerCode } from "@ds/mwpl-trees/index.ts";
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

/** Σ f·ℓ of the unconstrained (non-alphabetic) Huffman code over the same table. */
function huffmanCost(weights: ReadonlyMap<string, number> | undefined): number | undefined {
  if (!weights) return undefined;
  try {
    return new HuffmanCode<string>(weights).weightedPathLength;
  } catch {
    return undefined;
  }
}

export const huTuckerCode = defineStructure<HuTuckerCode<string>>({
  meta: {
    id: "hu-tucker-code",
    name: "HuTuckerCode",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (optimal alphabetic)",
    state: "plain",
    summary:
      "An optimal alphabetic prefix code: codewords are assigned in symbol order so they sort alphabetically, with the same leaf depths as the Hu–Tucker algorithm, built here with Garsia–Wachs.",
    useCases:
      "Choose Hu–Tucker when the code must preserve order, not just minimize bits: alphabetic codes let a decoder compare codewords as binary strings in symbol order, which is what ordered dictionaries, range scans and some database and search formats need. A plain Huffman code is cheaper or equal in weighted path length but permutes the alphabet, so it cannot support ordered lookup without an auxiliary table. Compared with the original Hu–Tucker algorithm, the Garsia–Wachs construction used here produces the same leaf depths with much simpler code, which is why most implementations reach for it. The trade-offs are a heavier build than Huffman (the implementation here is O(n²) worst case rather than the O(n log n) a balanced Garsia–Wachs sequence would give), a weighted path length that can exceed Huffman's by a small margin, and the sharp requirement that the frequency map's insertion order is the alphabetic order. Use plain Huffman when order does not matter, and the length-limited variant when the decoder's table size, not order, is the constraint.",
    complexity: [
      { operation: "build (Garsia–Wachs)", bound: "O(n²) worst case", note: "linear scan for the combination point per step" },
      { operation: "codes()", bound: "O(n + Σℓ)", note: "alphabetic words assigned in symbol order" },
      { operation: "encode", bound: "O(ℓ) per symbol" },
      { operation: "decode", bound: "O(bits)", note: "one trie step per bit" },
      { operation: "weightedPathLength", bound: "O(1)", note: "Σ f·ℓ of the alphabetic optimum" },
      { operation: "isPrefixFree / validate", bound: "O(n log n)" },
    ],
    caveats: [
      "The insertion order of the frequency map is the alphabetic order — reordering the JSON object changes the code.",
      "An alphabetic code is optimal only among alphabetic codes: its weighted path length can be larger than plain Huffman's for the same table.",
      "The implementation is Garsia–Wachs with a linear scan per combination, so it is O(n²) worst case rather than O(n log n).",
      "Codes are only valid for the alphabet they were built from; decode() consumes a complete bit string.",
      "This is a codec, not a Container (no size/toArray), and the adapter marks the state panel as non-container.",
    ],
    tags: ["prefix code", "hu-tucker", "alphabetic", "garsia-wachs", "compression", "ordered"],
  },

  factory: {
    create: () => {
      const code = new HuTuckerCode<string>(DEFAULT_FREQUENCIES);
      rememberFrequencies(code, DEFAULT_FREQUENCIES);
      return code;
    },
    initialState:
      "Built from the twenty-letter table; the map's key order (e t a o i n s h r d l u c m f w g y p b) is the required alphabetic order, so the codewords sort in exactly that order.",
  },

  methods: codeMethods<HuTuckerCode<string>>(),
  statics: [
    fromFrequenciesStatic(
      "HuTuckerCode<S>",
      (frequencies) => HuTuckerCode.fromFrequencies<string>(frequencies),
      "Build an optimal alphabetic code from a JSON frequency table. The object's key order is the alphabetic order. The result panel prints the new table and its cost; the page keeps the seeded instance because a prefix code exposes no toArray().",
    ),
  ],

  visualizer: {
    view: "Alphabetic code tree + table",
    note:
      "The tree is reconstructed from codes(): the trie of the actual codewords, which is what decode() walks. Because the words were assigned in symbol order, the leaves read left to right in alphabetic order. The compression panel adds plain Huffman's total, so the alphabetic constraint's cost is the gap between the bars.",
    render(host, code) {
      const weights = frequenciesOf(code);
      const stats = codeStats(code, weights);
      const huffman = huffmanCost(weights);
      const order = [...code.codes().keys()].join(" ");
      renderCodePage(host, code, {
        weights,
        weightLabel: "frequency",
        extraBars:
          huffman === undefined
            ? undefined
            : [{ label: "plain Huffman", value: huffman, tone: "normal" }],
        tableCaption:
          huffman === undefined
            ? `alphabetic order ${order} · Σ f·ℓ = ${bits(stats.weightedPathLength)} bits`
            : `alphabetic order ${order} · Σ f·ℓ = ${bits(stats.weightedPathLength)} bits vs plain Huffman ${bits(huffman)} bits (order costs ${bits(stats.weightedPathLength - huffman)} bits) and a ${stats.fixedBits}-bit fixed code at ${stats.fixedCost} bits`,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (code) => {
    const weights = frequenciesOf(code);
    const stats = codeStats(code, weights);
    const huffman = huffmanCost(weights);
    const order = [...code.codes().keys()];
    return [
      { label: "symbols", value: String(stats.symbols) },
      {
        label: "alphabetic order",
        value: order.join(" "),
        hint: "the frequency map's insertion order — the required symbol order",
      },
      {
        label: "weightedPathLength",
        value: `${bits(stats.weightedPathLength)} bits`,
        hint: "optimal among alphabetic codes",
      },
      {
        label: "plain Huffman",
        value: huffman === undefined ? "—" : `${bits(huffman)} bits`,
        hint: "the unconstrained optimum for the same table",
      },
      {
        label: "alphabetic overhead",
        value: huffman === undefined ? "—" : `${bits(stats.weightedPathLength - huffman)} bits`,
        hint: "what preserving order costs",
      },
      {
        label: "bits / symbol",
        value: stats.totalWeight > 0 ? stats.averageLength.toFixed(3) : "—",
      },
      {
        label: "compression",
        value: stats.fixedCost > 0 ? percent(stats.ratio) : "—",
        hint: "against the fixed-length baseline",
      },
      { label: "code lengths", value: `${stats.minLength}..${stats.maxLength}` },
    ];
  },
});
