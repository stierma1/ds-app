/**
 * AdaptiveHuffmanCode — a prefix code whose tree is rebuilt as symbols are observed.
 *
 * The teaching point is change: the history grid keeps one column per `update()` so the same
 * symbols visibly get different words as their counts grow, and unseen symbols are shown as NYT
 * escapes (their codes are the escape path plus a fixed-width alphabet index).
 */
import { AdaptiveHuffmanCode } from "@ds/mwpl-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  DEFAULT_ALPHABET,
  DEFAULT_UPDATES,
  bits,
  codeMethods,
  codeStats,
  frequenciesOf,
  historyOf,
  observationsOf,
  percent,
  rememberObservation,
  renderCodePage,
  resetObservations,
  startHistory,
} from "./code-shared.ts";
import type { ParamDescriptor } from "../../registry/types.ts";

const symbolParam: ParamDescriptor = {
  name: "symbol",
  type: "S",
  required: true,
  kind: "string",
  placeholder: "e",
  description:
    "One symbol of the fixed alphabet. An unknown symbol throws RangeError; each call records one observation and rebuilds the model.",
};

export const adaptiveHuffmanCode = defineStructure<AdaptiveHuffmanCode<string>>({
  meta: {
    id: "adaptive-huffman-code",
    name: "AdaptiveHuffmanCode",
    module: "mwpl-trees",
    phase: 3,
    family: "Prefix code (adaptive)",
    state: "plain",
    summary:
      "An adaptive Huffman code over a fixed alphabet: every observation updates symbol weights and rebuilds the code, while an NYT escape transmits symbols that have not been seen yet.",
    useCases:
      "Use an adaptive Huffman code for one-pass streaming compression where the decoder cannot be given the frequency table in advance: the encoder and decoder start from the same initial model and every decoded symbol updates it, so no table is ever transmitted. That makes it attractive for telemetry, log shipping and network protocols that must start compressing immediately and cannot afford a two-pass scan or a header. It also adapts: when the distribution shifts mid-stream, recent observations dominate and the code follows them, which a static Huffman table cannot do. The cost is speed and compression ratio — this implementation rebuilds the tree in O(σ log σ) per observation instead of the incremental sibling-property update of FGK/Vitter, and it never matches a static Huffman code built from the true frequencies. Compared with arithmetic coding it is far simpler and still whole-bit, so it trades a few percent of ratio for a model you can inspect at every step. Reach for the static Huffman code when the distribution is known, and for this one when it is not or when it moves.",
    complexity: [
      { operation: "constructor (alphabet)", bound: "O(σ)", note: "starts as a single NYT node" },
      { operation: "update(symbol)", bound: "O(σ log σ)", note: "records the observation and rebuilds the Huffman tree" },
      { operation: "reset", bound: "O(σ)", note: "restores the initial single-NYT model" },
      { operation: "codes()", bound: "O(σ + Σℓ)", note: "includes escape words for symbols not yet seen" },
      { operation: "encode", bound: "O(ℓ) per symbol", note: "reads each leaf path; never mutates the model" },
      { operation: "decode", bound: "O(1) per bit", note: "walks the current tree; call update() after each decoded symbol" },
      { operation: "weightedPathLength", bound: "O(1)", note: "Σ current counts · current code lengths" },
    ],
    caveats: [
      "codes() is not a plain leaf table while some symbols are unseen: those symbols get the NYT escape path plus a fixed-width alphabet index, so their words are longer.",
      "decode() decodes against the current model; in a real adaptive loop you must call update() for each decoded symbol or the two sides drift apart.",
      "reset() returns to the single-NYT model and forgets every observation — including the adapter's mirrored counts and history on this page.",
      "The alphabet is fixed at construction; update() throws RangeError for any symbol outside it.",
      "This is a codec, not a Container (no size/toArray), and the model is rebuilt per observation rather than updated incrementally.",
    ],
    tags: ["prefix code", "huffman", "adaptive", "streaming", "compression", "NYT", "entropy coding"],
  },

  factory: {
    create: () => {
      const code = new AdaptiveHuffmanCode<string>(DEFAULT_ALPHABET);
      startHistory(code);
      for (const symbol of DEFAULT_UPDATES) {
        code.update(symbol);
        rememberObservation(code, symbol);
      }
      return code;
    },
    initialState:
      "Alphabet of twenty letters (e t a o i n s h r d l u c m f w g y p b, raw index width 5), with six observations already applied (e, t, a, o, e, t). Fourteen symbols are still unseen, so the NYT escape is active; each update() adds a column to the history grid.",
  },

  methods: [
    ...codeMethods<AdaptiveHuffmanCode<string>>(),
    {
      name: "update",
      signature: "update(symbol: S): void",
      doc: "Record one observation and rebuild the code over the current weights.",
      params: [symbolParam],
      invoke: (code, args) => {
        const symbol = arg<string>(args, 0, "symbol");
        code.update(symbol);
        rememberObservation(code, symbol);
      },
      resultKind: "void",
      mutates: true,
      note: "One new column appears in the history grid; unseen symbols fall back to the NYT escape.",
    },
    {
      name: "reset",
      signature: "reset(): void",
      doc: "Restore the initial not-yet-transmitted model (a single NYT leaf).",
      invoke: (code) => {
        code.reset();
        resetObservations(code);
        startHistory(code);
      },
      resultKind: "void",
      mutates: true,
    },
  ],

  visualizer: {
    view: "Current code tree + changing table",
    note:
      "The tree is reconstructed from codes(); while a symbol is unseen its codeword is the NYT escape path plus a fixed-width alphabet index, so it appears below a shared escape prefix rather than as an ordinary leaf. Leaf weights are the observations this page has applied, mirrored from the update() calls it made — the class keeps its counts private.",
    render(host, code) {
      const observations = observationsOf(code);
      const weights = new Map<string, number>();
      let unseen = 0;
      for (const symbol of code.alphabet) {
        const count = observations.get(symbol) ?? 0;
        weights.set(symbol, count);
        if (count === 0) unseen += 1;
      }
      const stats = codeStats(code, weights, code.rawWidth);
      renderCodePage(host, code, {
        weights,
        weightLabel: "observed",
        unseenCount: unseen,
        history: historyOf(code),
        fixedBits: code.rawWidth,
        tableCaption:
          stats.totalWeight > 0
            ? `Σ count·ℓ = ${bits(stats.weightedPathLength)} bits over ${stats.totalWeight} observation(s) (${stats.averageLength.toFixed(3)} bits/symbol) vs ${stats.fixedBits} raw index bits at ${stats.fixedCost} — ${percent(stats.ratio)} fewer`
            : "No observations yet — every symbol is still an NYT escape of the same fixed width.",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (code) => {
    const observations = observationsOf(code);
    const weights = new Map<string, number>();
    let unseen = 0;
    let seen = 0;
    let total = 0;
    for (const symbol of code.alphabet) {
      const count = observations.get(symbol) ?? 0;
      weights.set(symbol, count);
      total += count;
      if (count > 0) seen += 1;
      else unseen += 1;
    }
    const stats = codeStats(code, weights, code.rawWidth);
    return [
      { label: "alphabet", value: String(code.alphabet.size), hint: "fixed at construction" },
      { label: "observations", value: String(total), hint: "counts mirrored from update() calls on this page" },
      { label: "seen symbols", value: `${seen} / ${code.alphabet.size}`, hint: "unseen symbols use the NYT escape" },
      {
        label: "NYT escape",
        value: unseen > 0 ? `active for ${unseen}` : "none — every symbol seen",
        hint: "the escape transmits a raw alphabet index of rawWidth bits",
      },
      { label: "raw index width", value: `${code.rawWidth} bits`, hint: "ceil(log2 alphabet size), min 1" },
      {
        label: "weightedPathLength",
        value: `${bits(stats.weightedPathLength)} bits`,
        hint: "Σ current count · current length",
      },
      {
        label: "bits / symbol",
        value: total > 0 ? stats.averageLength.toFixed(3) : "—",
        hint: "current model's weighted average",
      },
      { label: "code lengths", value: `${stats.minLength}..${stats.maxLength}`, hint: "includes escape words" },
    ];
  },
});
