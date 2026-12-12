/**
 * PHASE 7 — WaveletMatrix adapter (id `wavelet-matrix`).
 *
 * The matrix drops the tree's node boundaries: level l is simply bit l of every
 * symbol (most significant first) after the previous level stably partitioned
 * the sequence, and one `_zeros` count per level replaces the node arithmetic.
 * The page reads the real `_levels` and `_zeros` arrays and descends a
 * quantile/rank probe through them, so the difference from `WaveletTree` is
 * visible: no alphabet intervals, just positions and zero counts.
 */
import { WaveletMatrix } from "@ds/succinct/index.ts";
import type { RankSelectBitVector } from "@ds/succinct/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { createQueryMemory } from "../interval-trees/shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import { bitsPerElement } from "./shared.ts";

interface Step {
  level: number;
  low: number;
  high: number;
  bit: 0 | 1;
  zeros: number;
}

interface Probe {
  kind: "rank" | "quantile" | "access" | "select" | "rangeCount";
  text: string;
  steps: Step[];
}

const probe = createQueryMemory<Probe>();

function levelsOf(matrix: WaveletMatrix): RankSelectBitVector[] {
  return (matrix as unknown as { _levels: RankSelectBitVector[] })._levels;
}

function zerosOf(matrix: WaveletMatrix): Uint32Array {
  return (matrix as unknown as { _zeros: Uint32Array })._zeros;
}

function quantilePath(
  levels: readonly RankSelectBitVector[],
  zeros: Uint32Array,
  lo: number,
  hi: number,
  k: number,
): Step[] {
  const steps: Step[] = [];
  let low = lo;
  let high = hi;
  for (let level = 0; level < levels.length; level++) {
    const bits = levels[level];
    if (bits === undefined) break;
    const lowOnes = bits.rank(low, 1);
    const highOnes = bits.rank(high, 1);
    const lowZeros = low - lowOnes;
    const highZeros = high - highOnes;
    const zeroCount = highZeros - lowZeros;
    const left = k < zeroCount;
    steps.push({ level, low, high, bit: left ? 0 : 1, zeros: zeros[level] ?? 0 });
    if (left) {
      low = lowZeros;
      high = highZeros;
    } else {
      k -= zeroCount;
      low = (zeros[level] ?? 0) + lowOnes;
      high = (zeros[level] ?? 0) + highOnes;
    }
  }
  return steps;
}

function rankPath(
  levels: readonly RankSelectBitVector[],
  zeros: Uint32Array,
  symbol: number,
  index: number,
): Step[] {
  const steps: Step[] = [];
  let low = 0;
  let high = index;
  for (let level = 0; level < levels.length; level++) {
    const bits = levels[level];
    if (bits === undefined) break;
    const target = ((symbol >>> (levels.length - 1 - level)) & 1) as 0 | 1;
    const lowOnes = bits.rank(low, 1);
    const highOnes = bits.rank(high, 1);
    steps.push({ level, low, high, bit: target, zeros: zeros[level] ?? 0 });
    if (target === 0) {
      low = low - lowOnes;
      high = high - highOnes;
    } else {
      low = (zeros[level] ?? 0) + lowOnes;
      high = (zeros[level] ?? 0) + highOnes;
    }
  }
  return steps;
}

function paint(host: HTMLElement, matrix: WaveletMatrix): void {
  host.replaceChildren();
  const levels = levelsOf(matrix);
  const zeros = zerosOf(matrix);
  const bits = levels.map((level) => level.toArray());
  const sequence = matrix.toArray();
  const current = probe.recall(matrix);
  const steps = current?.steps ?? [];
  const stepAt = (level: number): Step | undefined => steps.find((step) => step.level === level);

  const rows: CellRowSpec[] = [
    {
      label: "original",
      cells: sequence.map((symbol, index) => ({
        text: String(symbol),
        tone: "normal" as const,
        title: `original position ${index} · symbol ${symbol}`,
      })),
    },
  ];
  for (let level = 0; level < bits.length; level++) {
    const step = stepAt(level);
    rows.push({
      label: `L${level} bit ${bits.length - 1 - level} · zeros ${zeros[level] ?? 0}`,
      cells: (bits[level] as Array<0 | 1>).map((bit, index) => ({
        text: String(bit),
        tone:
          step === undefined
            ? ("normal" as const)
            : index >= step.low && index < step.high
              ? ("hot" as const)
              : ("dim" as const),
        title: `level ${level} · position ${index} · bit ${bit}${step === undefined ? "" : ` · probe interval [${step.low},${step.high})`}`,
      })),
    });
  }

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption:
      current === undefined
        ? `wavelet matrix · ${bits.length} levels, each a rank/select vector of ${matrix.length} bits plus one zero count · run quantile or rank to map an interval level by level`
        : `${current.text} · hot cells are the mapped interval at that level; dim cells are outside it. Level l holds one bit of every symbol after stable partitioning, so positions are not original positions`,
    rows,
    colLabels: Array.from({ length: matrix.length }, (_unused, index) => String(index)),
    minWidth: 560,
    cellWidth: 34,
  });

  const facts = document.createElement("div");
  facts.setAttribute(
    "style",
    "font-size:11px;color:#93a1b1;padding:4px 6px;font-family:ui-monospace,Menlo,monospace",
  );
  facts.textContent = `${matrix.length} symbols · ${bits.length} levels · ${Array.from(zeros).join(" / ")} zeros per level · ${matrix.bitSize} bits (${bitsPerElement(matrix.bitSize, matrix.length)}) · no node boundaries: position → (zeros + rank1) or rank0`;
  host.append(facts);
}

export const waveletMatrix = defineStructure<WaveletMatrix>({
  meta: {
    id: "wavelet-matrix",
    name: "WaveletMatrix",
    module: "succinct",
    phase: 7,
    family: "Wavelet matrix",
    summary:
      "A wavelet matrix: one rank/select bit vector per bit of the alphabet, levels stably partitioned, so rank, select, quantile and range counting take O(log σ) without storing node boundaries.",
    useCases:
      "The matrix is the version that ships in practice when the alphabet is large or the sequence is huge: numeric column indexes, document-list intersections, range counting over sensor data, and compressed text self-indexes. It keeps the wavelet tree's n⌈log σ⌉ bits and O(log σ) queries but replaces per-node intervals with a single zero count per level, which simplifies construction and improves locality. The trade-off against a wavelet tree is shape versus speed: the matrix is flatter and often faster in practice, but it loses the explicit alphabet ranges that make tree-based rank and rangeCount easier to reason about and can cost an extra rank on some queries. Against a plain array or a Fenwick tree it trades update support for a compact static index that also answers quantiles.",
    complexity: [
      { operation: "access(i)", bound: "O(log σ)" },
      { operation: "rank(symbol, i)", bound: "O(log σ)" },
      { operation: "select(symbol, k)", bound: "O(log σ)" },
      { operation: "quantile(lo, hi, k)", bound: "O(log σ)" },
      { operation: "rangeCount(lo, hi, min, max)", bound: "O(log σ)" },
      { operation: "space", bound: "n⌈log σ⌉ + 32⌈log σ⌉ + o(n log σ) bits", note: "one zero count per level on top of the tree's bit vectors" },
    ],
    caveats: [
      "A wavelet matrix is not identical to a wavelet tree: there are no node intervals, so any algorithm that relies on alphabet ranges must be rewritten against zero counts.",
      "Level rows are in partitioned order, not original position order; the top row is the only one that matches the input sequence.",
      "Symbols are unsigned integers in [0, alphabetSize); fractional or negative input throws.",
      "The structure is static — changing a symbol means rebuilding the matrix.",
    ],
    tags: ["succinct", "wavelet matrix", "rank select", "quantile", "range counting", "static index"],
  },

  factory: {
    create: (ctx) => {
      const alphabet = 16;
      let state = (ctx.seed ^ 0x1b3c_9d7f) >>> 0;
      const sequence: number[] = [];
      for (let index = 0; index < 16; index++) {
        state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
        sequence.push((state >>> 9) % alphabet);
      }
      const matrix = WaveletMatrix.fromSequence(sequence, alphabet);
      probe.remember(matrix, {
        kind: "quantile",
        text: `quantile(0, ${matrix.length}, 5) = ${matrix.quantile(0, matrix.length, 5)}`,
        steps: quantilePath(levelsOf(matrix), zerosOf(matrix), 0, matrix.length, 5),
      });
      return matrix;
    },
    initialState:
      "16 seeded symbols over a 16-symbol alphabet (4 levels). The first paint descends quantile(0, 16, 5): one zero count per level and a shrinking position interval, with no alphabet intervals.",
  },

  methods: [
    {
      name: "quantile",
      signature: "quantile(lo: number, hi: number, k: number): number",
      doc: "The 0-based k-th smallest symbol in sequence[lo, hi).",
      params: [
        { name: "lo", type: "number", required: true, kind: "integer", placeholder: "0", description: "Range start." },
        { name: "hi", type: "number", required: true, kind: "integer", placeholder: "16", description: "Range end (exclusive)." },
        { name: "k", type: "number", required: true, kind: "integer", placeholder: "5", description: "0-based rank." },
      ],
      invoke: (matrix, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const k = arg<number>(args, 2, "k");
        const result = matrix.quantile(lo, hi, k);
        probe.remember(matrix, {
          kind: "quantile",
          text: `quantile(${lo}, ${hi}, ${k}) = ${result}`,
          steps: quantilePath(levelsOf(matrix), zerosOf(matrix), lo, hi, k),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "rank",
      signature: "rank(symbol: number, i: number): number",
      doc: "Occurrences of `symbol` in sequence[0, i).",
      params: [
        { name: "symbol", type: "number", required: true, kind: "integer", placeholder: "3", description: "Symbol in [0, alphabetSize)." },
        { name: "i", type: "number", required: true, kind: "integer", placeholder: "12", description: "Prefix length." },
      ],
      invoke: (matrix, args) => {
        const symbol = arg<number>(args, 0, "symbol");
        const index = arg<number>(args, 1, "i");
        const result = matrix.rank(symbol, index);
        probe.remember(matrix, {
          kind: "rank",
          text: `rank(${symbol}, ${index}) = ${result}`,
          steps: rankPath(levelsOf(matrix), zerosOf(matrix), symbol, index),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "access",
      signature: "access(i: number): number",
      doc: "The symbol at position `i` (read the bits down the levels).",
      params: [{ name: "i", type: "number", required: true, kind: "integer", placeholder: "0", description: "Position." }],
      invoke: (matrix, args) => {
        const index = arg<number>(args, 0, "i");
        const result = matrix.access(index);
        probe.remember(matrix, { kind: "access", text: `access(${index}) = ${result}`, steps: [] });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "select",
      signature: "select(symbol: number, k: number): number | undefined",
      doc: "Position of the k-th occurrence of `symbol`, or undefined past the end.",
      params: [
        { name: "symbol", type: "number", required: true, kind: "integer", placeholder: "3", description: "Symbol." },
        { name: "k", type: "number", required: true, kind: "integer", placeholder: "0", description: "0-based occurrence." },
      ],
      invoke: (matrix, args) => {
        const symbol = arg<number>(args, 0, "symbol");
        const k = arg<number>(args, 1, "k");
        const result = matrix.select(symbol, k);
        probe.remember(matrix, { kind: "select", text: `select(${symbol}, ${k}) = ${String(result)}`, steps: [] });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "rangeCount",
      signature: "rangeCount(lo, hi, minSymbol, maxSymbol): number",
      doc: "Symbols in the closed range [minSymbol, maxSymbol] inside sequence[lo, hi).",
      params: [
        { name: "lo", type: "number", required: true, kind: "integer", placeholder: "0", description: "Range start." },
        { name: "hi", type: "number", required: true, kind: "integer", placeholder: "16", description: "Range end." },
        { name: "minSymbol", type: "number", required: true, kind: "integer", placeholder: "2", description: "Smallest symbol (inclusive)." },
        { name: "maxSymbol", type: "number", required: true, kind: "integer", placeholder: "8", description: "Largest symbol (inclusive)." },
      ],
      invoke: (matrix, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const minSymbol = arg<number>(args, 2, "minSymbol");
        const maxSymbol = arg<number>(args, 3, "maxSymbol");
        const result = matrix.rangeCount(lo, hi, minSymbol, maxSymbol);
        probe.remember(matrix, {
          kind: "rangeCount",
          text: `rangeCount(${lo}, ${hi}, ${minSymbol}, ${maxSymbol}) = ${result}`,
          steps: [],
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "toArray",
      signature: "toArray(): number[]",
      doc: "Reconstruct the sequence.",
      invoke: (matrix) => matrix.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join(" ") : String(value)),
    },
    {
      name: "length",
      signature: "get length(): number",
      doc: "Sequence length.",
      invoke: (matrix) => matrix.length,
      resultKind: "number",
    },
    {
      name: "alphabetSize",
      signature: "get alphabetSize(): number",
      doc: "Symbol universe size.",
      invoke: (matrix) => matrix.alphabetSize,
      resultKind: "number",
    },
    {
      name: "bitSize",
      signature: "get bitSize(): number",
      doc: "All level vectors plus directories and zero counts, in bits.",
      invoke: (matrix) => matrix.bitSize,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check every level's rank/select vector, zero count and the reconstructed sequence.",
      invoke: (matrix) => matrix.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the sequence as JSON (the matrix is rebuilt on deserialize).",
      invoke: (matrix) => matrix.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromSequence",
      signature: "static fromSequence(sequence, alphabetSize): WaveletMatrix",
      doc: "Build from a symbol sequence over [0, alphabetSize).",
      params: [
        { name: "sequence", type: "number[]", required: true, kind: "json", placeholder: "[3,1,4,1,5,9]", description: "JSON array of symbols." },
        { name: "alphabetSize", type: "number", required: true, kind: "integer", placeholder: "10", description: "Symbol universe size." },
      ],
      invoke: (args) => WaveletMatrix.fromSequence(args[0] as number[], arg<number>(args, 1, "alphabetSize")),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): WaveletMatrix",
      doc: "Rebuild from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"WaveletMatrix",...}',
          description: "Serialized wavelet-matrix record.",
        },
      ],
      invoke: (args) => WaveletMatrix.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Levels + zero counts + query interval",
    note: "Real structure: levels are the live `_levels` vectors and the labels show the live `_zeros` counts. The probe interval is replayed with the matrix's own rank/zero-count arithmetic (no node boundaries), and the result is the method's return value.",
    render(host, matrix) {
      paint(host, matrix);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (matrix) => {
    const levels = levelsOf(matrix);
    const zeros = zerosOf(matrix);
    const current = probe.recall(matrix);
    return [
      { label: "length", value: String(matrix.length) },
      { label: "alphabet", value: String(matrix.alphabetSize) },
      { label: "levels", value: String(levels.length) },
      { label: "zeros / level", value: Array.from(zeros).join(" · ") },
      { label: "space", value: `${matrix.bitSize} bits`, hint: bitsPerElement(matrix.bitSize, Math.max(1, matrix.length)) },
      { label: "last query", value: current?.text ?? "—" },
    ];
  },
});
