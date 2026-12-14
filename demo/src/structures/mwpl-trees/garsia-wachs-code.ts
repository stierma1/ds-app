/**
 * GarsiaWachsCode — the optimal *alphabetic* prefix code by the Garsia–Wachs construction.
 *
 * Same contract and seed as the Hu–Tucker page, so the two can be compared directly: both reach the
 * same optimal cost, Garsia–Wachs with a rule that only ever combines adjacent nodes.
 */
import { GarsiaWachsCode, HuffmanCode } from "@ds/mwpl-trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  bits,
  codeMethods,
  codeStats,
  frequenciesOf,
  fromFrequenciesStatic,
  percent,
  renderCodePage,
  rememberFrequencies,
} from "./code-shared.ts";

/** The Hu–Tucker page's seed: twenty letters in A–Z key order (total weight 975, `e` = 127). */
const GARSIA_WACHS_FREQUENCIES: ReadonlyMap<string, number> = new Map([
  ["a", 82],
  ["b", 15],
  ["c", 28],
  ["d", 43],
  ["e", 127],
  ["f", 22],
  ["g", 20],
  ["h", 61],
  ["i", 70],
  ["l", 40],
  ["m", 24],
  ["n", 67],
  ["o", 75],
  ["p", 19],
  ["r", 60],
  ["s", 63],
  ["t", 91],
  ["u", 28],
  ["w", 20],
  ["y", 20],
]);

/** Same table as JSON, for the fromFrequencies static's parameter default. */
const GARSIA_WACHS_FREQUENCY_JSON = JSON.stringify(Object.fromEntries(GARSIA_WACHS_FREQUENCIES));

/** True when `words` is lexicographically non-decreasing — the alphabetic-code invariant. */
function isAlphabetic(words: readonly string[]): boolean {
  for (let index = 1; index < words.length; index++) {
    if (words[index] < words[index - 1]) return false;
  }
  return true;
}

/** Σ f·ℓ of the unconstrained (non-alphabetic) Huffman code over the same table. */
function huffmanCost(weights: ReadonlyMap<string, number> | undefined): number | undefined {
  if (!weights) return undefined;
  try {
    return new HuffmanCode<string>(weights).weightedPathLength;
  } catch {
    return undefined;
  }
}

export const garsiaWachsCode = defineStructure<GarsiaWachsCode<string>>({
  meta: {
    id: "garsia-wachs-code",
    name: "GarsiaWachsCode",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (optimal alphabetic)",
    state: "plain",
    summary:
      "An optimal alphabetic prefix code: codewords are assigned in symbol order so they sort alphabetically, built by Garsia–Wachs: combine an adjacent pair, slide it left past lighter nodes, read off leaf levels, recombine alphabetically.",
    useCases:
      "Choose an alphabetic code when the code must preserve order, not just minimize bits: codewords then compare as binary strings in symbol order, which is what ordered dictionaries, range scans over compressed keys and optimal alphabetic search trees need. Garsia–Wachs is the construction most implementations use: it gives the same optimal cost as Hu–Tucker, but every step combines two adjacent nodes, so there is no compatibility test to get wrong. Compared with plain Huffman, the weighted path length can be slightly larger, because Huffman may permute the alphabet. The build here is O(n²) worst case, a linear scan per combination; the O(n log n) bound of the original paper needs a balanced search structure over the working sequence. As with Hu–Tucker, the frequency map's insertion order is the alphabetic order. Use plain Huffman when order does not matter.",
    complexity: [
      { operation: "build (Garsia–Wachs)", bound: "O(n²) worst case", note: "linear scan for the combination point per step" },
      { operation: "codes()", bound: "O(n + Σℓ)", note: "alphabetic words assigned in symbol order" },
      { operation: "encode", bound: "O(ℓ) per symbol" },
      { operation: "decode", bound: "O(bits)", note: "one trie step per bit" },
      { operation: "weightedPathLength", bound: "O(1)", note: "Σ f·ℓ of the alphabetic optimum" },
      { operation: "isPrefixFree / validate", bound: "O(n log n)" },
    ],
    caveats: [
      "Garsia–Wachs requires the alphabet in sorted order, and the library does not sort for you: the insertion order of the frequency map IS the alphabetic order. This page seeds the table A–Z (a b c d e f g h i l m n o p r s t u w y), so the codewords come out non-decreasing across that same sequence.",
      "Because the library trusts insertion order, a table keyed in frequency order (e t a o i n …) would still build a valid code — but one that is alphabetic in that arbitrary order, not in A–Z. The invariant is only meaningful against a sorted seed.",
      "An alphabetic code is optimal only among alphabetic codes: on this A–Z table its weighted path length is 4027 bits against plain Huffman's 3992, so preserving order costs 35 bits (0.9%). Seeded in frequency order the two coincide at 3992 — but that is an artifact of the input order, not evidence that the constraint is free.",
      "Each combination scans for the leftmost j with w[j−1] ≤ w[j+1], so the build is O(n²) worst case rather than O(n log n). It reaches the same cost as HuTuckerCode; with tied weights the two can pick different, equally optimal codes.",
      "Codes are only valid for the alphabet they were built from; decode() consumes a complete bit string.",
      "This is a codec, not a Container (no size/toArray), and the adapter marks the state panel as non-container.",
    ],
    tags: ["prefix code", "garsia-wachs", "alphabetic", "compression", "ordered"],
  },

  factory: {
    create: () => {
      const code = new GarsiaWachsCode<string>(GARSIA_WACHS_FREQUENCIES);
      rememberFrequencies(code, GARSIA_WACHS_FREQUENCIES);
      return code;
    },
    initialState:
      "Built from the twenty-letter table seeded in A–Z key order (a b c d e f g h i l m n o p r s t u w y, e = 127). That key order is the required alphabetic order and the library does not sort — so codes() lists the symbols A–Z and the codewords are lexicographically non-decreasing.",
  },

  methods: codeMethods<GarsiaWachsCode<string>>(),
  statics: [
    fromFrequenciesStatic(
      "GarsiaWachsCode<S>",
      (frequencies) => GarsiaWachsCode.fromFrequencies<string>(frequencies),
      "Build an optimal alphabetic code from a JSON frequency table. The object's key order is the alphabetic order — the library does not sort it, so supply the symbols A–Z to get a code that is alphabetic in the ordinary sense. The result panel prints the new table and its cost; the page keeps the seeded instance because a prefix code exposes no toArray().",
      GARSIA_WACHS_FREQUENCY_JSON,
    ),
  ],

  visualizer: {
    view: "Alphabetic code tree + table",
    note:
      "The tree is reconstructed from codes(): the trie of the actual codewords, which is what decode() walks. The page seeds the frequency map in A–Z key order and the library takes that key order as the alphabetic order (it does not sort), so the table is listed A–Z and the codewords are lexicographically non-decreasing across it — that check is computed from codes(), not asserted. The compression panel adds plain Huffman's total, so the alphabetic constraint's cost is the gap between the bars.",
    render(host, code) {
      const weights = frequenciesOf(code);
      const stats = codeStats(code, weights);
      const huffman = huffmanCost(weights);
      const table = code.codes();
      const order = [...table.keys()];
      const words = [...table.values()];
      const sorted = isAlphabetic(words);
      const sortedSymbols = order.every(
        (symbol, index) => index === 0 || order[index - 1] < symbol,
      );
      const check =
        `A–Z keys: ${sortedSymbols ? "yes" : "no"} · codewords non-decreasing over that order: ${
          sorted ? "yes" : "NO"
        } (checked on all ${words.length})`;
      renderCodePage(host, code, {
        weights,
        weightLabel: "frequency",
        extraBars:
          huffman === undefined
            ? undefined
            : [{ label: "plain Huffman", value: huffman, tone: "normal" }],
        tableCaption:
          `alphabetic order ${order.join(" ")} · ${check} · Σ f·ℓ = ${bits(stats.weightedPathLength)} bits` +
          (huffman === undefined
            ? ""
            : ` vs plain Huffman ${bits(huffman)} bits (order costs ${bits(
                stats.weightedPathLength - huffman,
              )} bits) and a ${stats.fixedBits}-bit fixed code at ${stats.fixedCost} bits`),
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
    const sorted = isAlphabetic([...code.codes().values()]);
    return [
      { label: "symbols", value: String(stats.symbols) },
      {
        label: "alphabetic order",
        value: order.join(" "),
        hint: "the frequency map's insertion order, seeded here A–Z — the required symbol order",
      },
      {
        label: "codewords sorted",
        value: sorted ? "yes (lexicographic)" : "NO",
        hint: "codes() is non-decreasing over the A–Z alphabet, computed from the table",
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
        hint: "what preserving A–Z order costs on this table",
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
