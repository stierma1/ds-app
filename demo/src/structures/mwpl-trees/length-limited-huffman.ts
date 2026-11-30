/**
 * LengthLimitedHuffman — package-merge Huffman with a hard cap on codeword length.
 *
 * The page adds one comparison to the shared code view: the unconstrained Huffman cost, so the
 * price of the length limit is visible. An infeasible limit is a constructor error, surfaced in the
 * result panel with the feasibility condition documented in `caveats`.
 */
import { HuffmanCode, LengthLimitedHuffman } from "@ds/mwpl-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import type { PrefixCode } from "@ds/mwpl-trees/index.ts";
import {
  DEFAULT_FREQUENCIES,
  bits,
  codeMethods,
  codeStats,
  describeCode,
  frequenciesFromJson,
  frequenciesOf,
  percent,
  renderCodePage,
  rememberFrequencies,
} from "./code-shared.ts";

const maxLengthParam: ParamDescriptor = {
  name: "maxLength",
  type: "number | { maxLength?: number }",
  required: false,
  kind: "integer",
  default: "5",
  placeholder: "5",
  description:
    "Longest allowed codeword. Feasible iff |alphabet| ≤ 2^maxLength; with the seeded twenty letters, 4 (2⁴ = 16 < 20) is infeasible and throws RangeError, while 5 (the default) is feasible and binds.",
};

/** Σ f·ℓ of the unconstrained Huffman code over the same table, for the comparison bars. */
function unconstrainedCost(weights: ReadonlyMap<string, number> | undefined): number | undefined {
  if (!weights) return undefined;
  try {
    return new HuffmanCode<string>(weights).weightedPathLength;
  } catch {
    return undefined;
  }
}

export const lengthLimitedHuffman = defineStructure<LengthLimitedHuffman<string>>({
  meta: {
    id: "length-limited-huffman",
    name: "LengthLimitedHuffman",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (length-bounded)",
    state: "plain",
    summary:
      "A Huffman code with every codeword capped at maxLength bits, built by package-merge so the weighted path length is minimal subject to that bound.",
    useCases:
      "Reach for a length-limited code whenever the decoder must bound its table or its worst-case read: a hardware Huffman decoder has a fixed window, a table-driven software decoder wants a small lookup array, and formats such as DEFLATE cap codewords at 15 bits so no single symbol can stall the stream. Package-merge gives the optimal prefix code under the cap, so compared with plain Huffman you pay only the small WPL increase that the bound forces, and you can quantify it exactly—the page shows both costs side by side. Compared with blocking or escaping tricks, a length-limited code keeps decoding a single trie walk and keeps the table compact, which is why it is the standard answer to a decoder constraint rather than a workaround. The trade-offs are a slower construction (O(n·L) rather than O(n log n)) and a hard feasibility rule: a limit L can only represent an alphabet of at most 2^L symbols, and an infeasible limit throws RangeError rather than silently degrading. When no cap is needed, plain Huffman is cheaper to build and no worse; when order must be preserved, Hu–Tucker is the alphabetic analogue.",
    complexity: [
      { operation: "build (package-merge)", bound: "O(n · L)", note: "L = maxLength; degenerates to O(n log n) Huffman when L ≥ n − 1" },
      { operation: "codes()", bound: "O(n + Σℓ)", note: "canonical assignment from the package-merge lengths" },
      { operation: "encode", bound: "O(ℓ) per symbol" },
      { operation: "decode", bound: "O(bits)", note: "bounded by L steps per symbol" },
      { operation: "maxLength", bound: "O(1)", note: "readonly field; also the bound used by the decoder" },
      { operation: "weightedPathLength", bound: "O(1)", note: "minimal Σf·ℓ subject to the cap" },
    ],
    caveats: [
      "An infeasible limit throws RangeError: a limit L can represent at most 2^L symbols, so L must be at least ceil(log2 |alphabet|). With the seeded twenty letters, maxLength 4 (2⁴ = 16 < 20) throws.",
      "maxLength must be a positive integer; zero, negative and fractional values throw RangeError before construction starts.",
      "When maxLength ≥ n − 1 the constraint is vacuous and package-merge returns the ordinary Huffman lengths — the result still reports the requested maxLength.",
      "Codes are only valid for the alphabet they were built from; encode() throws RangeError for anything else, and decode() needs a complete bit string.",
      "This is a codec, not a Container (no size/toArray), and the adapter marks the state panel as non-container.",
    ],
    tags: ["prefix code", "huffman", "length-limited", "package-merge", "deflate", "hardware decoder", "compression"],
  },

  factory: {
    create: () => {
      const code = new LengthLimitedHuffman<string>(DEFAULT_FREQUENCIES, 5);
      rememberFrequencies(code, DEFAULT_FREQUENCIES);
      return code;
    },
    initialState:
      "Built from the twenty-letter English-ish table with maxLength 5 (feasible: 20 ≤ 2⁵) — a cap that binds, since unconstrained Huffman uses a few 6-bit words. Try maxLength 4 to see the infeasible-limit RangeError.",
  },

  methods: codeMethods<LengthLimitedHuffman<string>>(),
  statics: [
    {
      name: "fromFrequencies",
      signature:
        "static fromFrequencies(frequencies: ReadonlyMap<S, number>, options?: number | { maxLength?: number }): LengthLimitedHuffman<S>",
      doc: "Build a length-limited code from a JSON frequency table and an optional cap. An infeasible cap throws RangeError; the result panel prints the new table, its cost and the unconstrained Huffman cost.",
      params: [frequenciesParamForStatic(), maxLengthParam],
      invoke: (args) => {
        const frequencies = frequenciesFromJson(arg(args, 0, "frequencies"));
        const maxLength = optArg<number>(args, 1);
        const code = LengthLimitedHuffman.fromFrequencies<string>(
          frequencies,
          maxLength === undefined ? undefined : maxLength,
        );
        rememberFrequencies(code, frequencies);
        return code;
      },
      formatResult: (value) =>
        describeCode(value as PrefixCode<string>, frequenciesOf(value as object)),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Code tree + limit cost",
    note:
      "The tree is reconstructed from codes(): the trie of the actual codewords, which is what decode() walks. The compression panel adds the unconstrained Huffman total, so the cost of the length cap is the gap between the two bars.",
    render(host, code) {
      const weights = frequenciesOf(code);
      const stats = codeStats(code, weights);
      const huffman = unconstrainedCost(weights);
      renderCodePage(host, code, {
        weights,
        weightLabel: "frequency",
        extraBars:
          huffman === undefined
            ? undefined
            : [{ label: "unconstrained Huffman", value: huffman, tone: "normal" }],
        tableCaption:
          huffman === undefined
            ? `maxLength ${code.maxLength} · Σ f·ℓ = ${bits(stats.weightedPathLength)} bits`
            : `maxLength ${code.maxLength} · Σ f·ℓ = ${bits(stats.weightedPathLength)} bits vs unconstrained Huffman ${bits(huffman)} bits (limit costs ${bits(stats.weightedPathLength - huffman)} bits) and a ${stats.fixedBits}-bit fixed code at ${stats.fixedCost} bits`,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (code) => {
    const weights = frequenciesOf(code);
    const stats = codeStats(code, weights);
    const huffman = unconstrainedCost(weights);
    return [
      { label: "maxLength", value: String(code.maxLength), hint: "readonly cap; decode is bounded by it" },
      {
        label: "feasible",
        value: stats.symbols <= 2 ** code.maxLength ? "yes" : "no",
        hint: "a cap L can represent at most 2^L symbols",
      },
      {
        label: "weightedPathLength",
        value: `${bits(stats.weightedPathLength)} bits`,
        hint: "minimal Σ f·ℓ subject to the cap",
      },
      {
        label: "unconstrained Huffman",
        value: huffman === undefined ? "—" : `${bits(huffman)} bits`,
        hint: "the same table without a cap",
      },
      {
        label: "cost of the limit",
        value: huffman === undefined ? "—" : `${bits(stats.weightedPathLength - huffman)} bits`,
        hint: "what the decoder's bounded window buys",
      },
      {
        label: "bits / symbol",
        value: stats.totalWeight > 0 ? stats.averageLength.toFixed(3) : "—",
      },
      {
        label: "fixed-length baseline",
        value: `${stats.fixedBits} bits/symbol`,
        hint: `ceil(log2 ${stats.symbols})`,
      },
      {
        label: "compression",
        value: stats.fixedCost > 0 ? percent(stats.ratio) : "—",
        hint: "against the fixed-length baseline",
      },
      { label: "code lengths", value: `${stats.minLength}..${stats.maxLength}`, hint: "capped by maxLength" },
    ];
  },
});

/** The shared frequency param, phrased for a static builder. */
function frequenciesParamForStatic(): ParamDescriptor {
  return {
    name: "frequencies",
    type: "ReadonlyMap<S, number>",
    required: true,
    kind: "json",
    placeholder: '{"a":45,"b":13,"c":12,"d":16,"e":9,"f":5}',
    description:
      'JSON object mapping symbol → positive weight. Object keys become string symbols; weights must be positive and finite.',
  };
}
