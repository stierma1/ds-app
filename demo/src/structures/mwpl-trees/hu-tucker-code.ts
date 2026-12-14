/**
 * HuTuckerCode — the optimal *alphabetic* prefix code, built with the three Hu–Tucker phases.
 *
 * The extra teaching point over Huffman: the input map's order is the required alphabetical order,
 * and the resulting codewords sort in exactly that order, so the tree's leaves read left to right in
 * alphabetic order.
 */
import { HuffmanCode, HuTuckerCode } from "@ds/mwpl-trees/index.ts";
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

/**
 * The Hu–Tucker seed: the same twenty letters and the same frequencies as the shared English table,
 * but emitted in **A–Z key order** — because this structure, unlike Huffman, is order-sensitive.
 *
 * The library reads the map's insertion order as the required alphabetical order; it does not sort
 * the symbols itself. Seeding in letter-frequency order (e t a o i n s h r d l u c m f w g y p b)
 * therefore produced an *alphabetic* code over a non-alphabetic sequence of symbols: the codewords
 * were monotone in that arbitrary order, not in A–Z, so the property this page demonstrates was
 * never actually exercised. Total weight is unchanged at 975; `e` is still 127.
 */
const HU_TUCKER_FREQUENCIES: ReadonlyMap<string, number> = new Map([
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
const HU_TUCKER_FREQUENCY_JSON = JSON.stringify(Object.fromEntries(HU_TUCKER_FREQUENCIES));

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

export const huTuckerCode = defineStructure<HuTuckerCode<string>>({
  meta: {
    id: "hu-tucker-code",
    name: "HuTuckerCode",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (optimal alphabetic)",
    state: "plain",
    summary:
      "An optimal alphabetic prefix code: codewords are assigned in symbol order so they sort alphabetically, built by the Hu–Tucker algorithm: combine minimum compatible pairs, read off leaf levels, recombine alphabetically.",
    useCases:
      "Choose Hu–Tucker when the code must preserve order, not just minimize bits: alphabetic codes let a decoder compare codewords as binary strings in symbol order, which is what ordered dictionaries, range scans and some database and search formats need. A plain Huffman code is cheaper or equal in weighted path length but permutes the alphabet, so it cannot support ordered lookup without an auxiliary table. Garsia–Wachs (the next page) reaches the same optimal cost with a simpler rule, which is why most implementations reach for it; Hu–Tucker is here because it is the classic algorithm and its compatible-pair rule is the idea the later ones build on. The trade-offs are a heavier build than Huffman (O(n²) here, against Huffman's O(n log n)), a weighted path length that can exceed Huffman's by a small margin, and the sharp requirement that the frequency map's insertion order is the alphabetic order. Use plain Huffman when order does not matter, and the length-limited variant when the decoder's table size, not order, is the constraint.",
    complexity: [
      { operation: "build (Hu–Tucker)", bound: "O(n²)", note: "one sweep for the minimum compatible pair per step" },
      { operation: "codes()", bound: "O(n + Σℓ)", note: "alphabetic words assigned in symbol order" },
      { operation: "encode", bound: "O(ℓ) per symbol" },
      { operation: "decode", bound: "O(bits)", note: "one trie step per bit" },
      { operation: "weightedPathLength", bound: "O(1)", note: "Σ f·ℓ of the alphabetic optimum" },
      { operation: "isPrefixFree / validate", bound: "O(n log n)" },
    ],
    caveats: [
      "Hu–Tucker requires the alphabet in sorted order, and the library does not sort for you: the insertion order of the frequency map IS the alphabetic order. This page seeds the table A–Z (a b c d e f g h i l m n o p r s t u w y), so the codewords come out non-decreasing across that same sequence.",
      "Because the library trusts insertion order, a table keyed in frequency order (e t a o i n …) would still build a valid code — but one that is alphabetic in that arbitrary order, not in A–Z. The invariant is only meaningful against a sorted seed.",
      "An alphabetic code is optimal only among alphabetic codes: on this A–Z table its weighted path length is 4027 bits against plain Huffman's 3992, so preserving order costs 35 bits (0.9%). Seeded in frequency order the two coincide at 3992 — but that is an artifact of the input order, not evidence that the constraint is free.",
      "Each combination sweeps the working sequence once, so the build is O(n²). GarsiaWachsCode reaches the same cost with a simpler rule; with tied weights the two can pick different, equally optimal codes.",
      "Codes are only valid for the alphabet they were built from; decode() consumes a complete bit string.",
      "This is a codec, not a Container (no size/toArray), and the adapter marks the state panel as non-container.",
    ],
    tags: ["prefix code", "hu-tucker", "alphabetic", "compression", "ordered"],
  },

  factory: {
    create: () => {
      const code = new HuTuckerCode<string>(HU_TUCKER_FREQUENCIES);
      rememberFrequencies(code, HU_TUCKER_FREQUENCIES);
      return code;
    },
    initialState:
      "Built from the twenty-letter table seeded in A–Z key order (a b c d e f g h i l m n o p r s t u w y, e = 127). That key order is the required alphabetic order and the library does not sort — so codes() lists the symbols A–Z and the codewords are lexicographically non-decreasing.",
  },

  methods: codeMethods<HuTuckerCode<string>>(),
  statics: [
    fromFrequenciesStatic(
      "HuTuckerCode<S>",
      (frequencies) => HuTuckerCode.fromFrequencies<string>(frequencies),
      "Build an optimal alphabetic code from a JSON frequency table. The object's key order is the alphabetic order — the library does not sort it, so supply the symbols A–Z to get a code that is alphabetic in the ordinary sense. The result panel prints the new table and its cost; the page keeps the seeded instance because a prefix code exposes no toArray().",
      HU_TUCKER_FREQUENCY_JSON,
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
