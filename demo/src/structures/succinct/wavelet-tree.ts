/**
 * PHASE 7 — WaveletTree adapter (id `wavelet-tree`).
 *
 * Reads the real `_levels` bit vectors of the levelwise wavelet tree: each level
 * is one rank/select vector whose nodes are concatenated left to right, and a
 * symbol range [lo, hi) splits at its midpoint. The page draws the sequence, the
 * bit vector per level with its alphabet ranges, and the exact node interval a
 * rank/quantile probe descends through (replayed with the library's own
 * rank arithmetic, so the highlighted cells are the ones the query reads).
 */
import { WaveletTree } from "@ds/succinct/index.ts";
import type { RankSelectBitVector } from "@ds/succinct/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { createQueryMemory } from "../interval-trees/shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import { bitsPerElement } from "./shared.ts";

interface Step {
  level: number;
  /** Node interval in this level's concatenated bit vector. */
  start: number;
  end: number;
  /** Symbol range the node covers. */
  lo: number;
  hi: number;
  /** Positions the probe actually reads within the node. */
  scanFrom: number;
  scanTo: number;
  bit: 0 | 1;
}

interface Probe {
  kind: "rank" | "quantile" | "rangeCount" | "access" | "select";
  text: string;
  steps: Step[];
}

const probe = createQueryMemory<Probe>();

function levelsOf(tree: WaveletTree): RankSelectBitVector[] {
  return (tree as unknown as { _levels: RankSelectBitVector[] })._levels;
}

function quantilePath(
  levels: readonly RankSelectBitVector[],
  length: number,
  alphabet: number,
  lo: number,
  hi: number,
  k: number,
): Step[] {
  const steps: Step[] = [];
  let start = 0;
  let end = length;
  let low = lo;
  let high = hi;
  let symbolLo = 0;
  let symbolHi = alphabet;
  for (let level = 0; symbolHi - symbolLo > 1 && end > start; level++) {
    const bits = levels[level];
    if (bits === undefined) break;
    const startOnes = bits.rank(start, 1);
    const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
    const lowOnes = bits.rank(low, 1) - startOnes;
    const highOnes = bits.rank(high, 1) - startOnes;
    const lowZeros = low - start - lowOnes;
    const highZeros = high - start - highOnes;
    const zeroCount = highZeros - lowZeros;
    const middle = Math.floor((symbolLo + symbolHi) / 2);
    const left = k < zeroCount;
    steps.push({
      level,
      start,
      end,
      lo: symbolLo,
      hi: symbolHi,
      scanFrom: low,
      scanTo: high,
      bit: left ? 0 : 1,
    });
    if (left) {
      low = start + lowZeros;
      high = start + highZeros;
      end = start + nodeZeros;
      symbolHi = middle;
    } else {
      k -= zeroCount;
      low = start + nodeZeros + lowOnes;
      high = start + nodeZeros + highOnes;
      start += nodeZeros;
      symbolLo = middle;
    }
  }
  return steps;
}

function rankPath(
  levels: readonly RankSelectBitVector[],
  length: number,
  alphabet: number,
  symbol: number,
  index: number,
): Step[] {
  const steps: Step[] = [];
  let start = 0;
  let end = length;
  let position = index;
  let symbolLo = 0;
  let symbolHi = alphabet;
  for (let level = 0; symbolHi - symbolLo > 1 && end > start; level++) {
    const bits = levels[level];
    if (bits === undefined) break;
    const startOnes = bits.rank(start, 1);
    const nodeZeros = end - start - (bits.rank(end, 1) - startOnes);
    const before = bits.rank(position, 1) - startOnes;
    const middle = Math.floor((symbolLo + symbolHi) / 2);
    const left = symbol < middle;
    steps.push({
      level,
      start,
      end,
      lo: symbolLo,
      hi: symbolHi,
      scanFrom: start,
      scanTo: position,
      bit: left ? 0 : 1,
    });
    if (left) {
      position = start + (position - start - before);
      end = start + nodeZeros;
      symbolHi = middle;
    } else {
      position = start + nodeZeros + before;
      start += nodeZeros;
      symbolLo = middle;
    }
  }
  return steps;
}

function toneFor(step: Step | undefined, index: number): "hot" | "normal" | "dim" {
  if (step === undefined) return "normal";
  if (index >= step.scanFrom && index < step.scanTo) return "hot";
  return index >= step.start && index < step.end ? "normal" : "dim";
}

function paint(host: HTMLElement, tree: WaveletTree): void {
  host.replaceChildren();
  const levels = levelsOf(tree);
  const bits = levels.map((level) => level.toArray());
  const sequence = tree.toArray();
  const current = probe.recall(tree);
  const steps = current?.steps ?? [];
  const stepAt = (level: number): Step | undefined => steps.find((step) => step.level === level);

  const rows: CellRowSpec[] = [
    {
      label: "sequence",
      cells: sequence.map((symbol, index) => ({
        text: String(symbol),
        tone: "normal" as const,
        title: `position ${index} · symbol ${symbol} · binary ${symbol.toString(2).padStart(Math.max(1, Math.log2(tree.alphabetSize)), "0")}`,
      })),
    },
  ];
  for (let level = 0; level < bits.length; level++) {
    const step = stepAt(level);
    rows.push({
      label:
        step === undefined
          ? `L${level}`
          : `L${level} [${step.lo},${step.hi}) → ${step.bit === 0 ? "left" : "right"}`,
      cells: (bits[level] as Array<0 | 1>).map((bit, index) => ({
        text: String(bit),
        tone: toneFor(step, index),
        title: `level ${level} · position ${index} · bit ${bit}${step === undefined ? "" : ` · node [${step.start},${step.end}) range [${step.scanFrom},${step.scanTo})`}`,
      })),
    });
  }

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption:
      current === undefined
        ? `wavelet tree · alphabet ${tree.alphabetSize} → ${bits.length} levels · each level is one rank/select vector of ${tree.length} bits; run rank or quantile to highlight a root-to-leaf path`
        : `${current.text} · hot cells are the range the probe reads, normal cells are the rest of the current node, dim cells belong to other nodes`,
    rows,
    colLabels: Array.from({ length: tree.length }, (_unused, index) => String(index)),
    minWidth: 560,
    cellWidth: 34,
  });

  const facts = document.createElement("div");
  facts.setAttribute(
    "style",
    "font-size:11px;color:#93a1b1;padding:4px 6px;font-family:ui-monospace,Menlo,monospace",
  );
  facts.textContent = `${tree.length} symbols · ${bits.length} levels · ${tree.bitSize} bits (${bitsPerElement(tree.bitSize, tree.length)}) · descent: rank0/rank1 map a node's positions to its children`;
  host.append(facts);
}

export const waveletTree = defineStructure<WaveletTree>({
  meta: {
    id: "wavelet-tree",
    name: "WaveletTree",
    module: "succinct",
    phase: 7,
    family: "Wavelet tree (levelwise)",
    summary:
      "A wavelet tree over a symbol sequence: each level splits every alive alphabet range at its midpoint and stores one rank/select bit vector, so rank, select, quantile and range counting descend in O(log σ).",
    useCases:
      "Wavelet trees answer order-statistic and range queries on sequences without materialising a per-symbol index: document retrieval (rank of a term in a prefix), range counting of values in a subarray, quantile/median queries, and compressed text indexes. The library stores each depth's nodes concatenated into one bit vector, so space is n⌈log σ⌉ bits plus directories and query time is O(log σ) rank calls. The trade-off against a plain per-symbol inverted index is space (a few bits per symbol instead of 32-bit positions) but slower and more indirect access; against a wavelet matrix the tree keeps explicit alphabet ranges, which makes rank and range queries slightly cheaper and the shape easier to explain, at the cost of extra rank calls to find node boundaries. Reach for the tree when you want the textbook levelwise decomposition and rangeCount.",
    complexity: [
      { operation: "access(i)", bound: "O(log σ)" },
      { operation: "rank(symbol, i)", bound: "O(log σ)" },
      { operation: "select(symbol, k)", bound: "O(log σ)" },
      { operation: "quantile(lo, hi, k)", bound: "O(log σ)" },
      { operation: "rangeCount(lo, hi, min, max)", bound: "O(log σ)" },
      { operation: "space", bound: "n⌈log σ⌉ + o(n log σ) bits", note: "one bit vector per level plus ~7% rank/select directories" },
    ],
    caveats: [
      "Symbols are integers in [0, alphabetSize); a non-power-of-two alphabet still costs ⌈log2 σ⌉ levels and pads reached leaves with 0 bits.",
      "Level bit vectors are in level order after stable partitioning, not original position order — the sequence row above the levels is the ground truth.",
      "A wavelet tree is not identical to a wavelet matrix: the matrix discards node boundaries and needs one zero count per level, which changes the rank arithmetic.",
      "`quantile` requires 0 ≤ k < hi − lo and throws on an empty range; `rangeCount` accepts lo = hi (returns 0).",
    ],
    tags: ["succinct", "wavelet tree", "rank select", "quantile", "range counting", "sequence index"],
  },

  factory: {
    create: (ctx) => {
      const alphabet = 16;
      let state = (ctx.seed ^ 0x2f6e_2b1d) >>> 0;
      const sequence: number[] = [];
      for (let index = 0; index < 16; index++) {
        state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
        sequence.push((state >>> 12) % alphabet);
      }
      const tree = WaveletTree.fromSequence(sequence, alphabet);
      const steps = quantilePath(levelsOf(tree), tree.length, alphabet, 0, tree.length, 7);
      probe.remember(tree, {
        kind: "quantile",
        text: `quantile(0, ${tree.length}, 7) = ${tree.quantile(0, tree.length, 7)}`,
        steps,
      });
      return tree;
    },
    initialState:
      "16 seeded symbols over a 16-symbol alphabet (4 levels). First paint shows quantile over the whole sequence: the k-th smallest symbol's root-to-leaf path, with each node's readable range hot.",
  },

  methods: [
    {
      name: "rank",
      signature: "rank(symbol: number, i: number): number",
      doc: "Occurrences of `symbol` in sequence[0, i), by descending one root-to-leaf path.",
      params: [
        { name: "symbol", type: "number", required: true, kind: "integer", placeholder: "3", description: "Symbol in [0, alphabetSize)." },
        { name: "i", type: "number", required: true, kind: "integer", placeholder: "12", description: "Prefix length." },
      ],
      invoke: (tree, args) => {
        const symbol = arg<number>(args, 0, "symbol");
        const index = arg<number>(args, 1, "i");
        const result = tree.rank(symbol, index);
        probe.remember(tree, {
          kind: "rank",
          text: `rank(${symbol}, ${index}) = ${result}`,
          steps: rankPath(levelsOf(tree), tree.length, tree.alphabetSize, symbol, index),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "quantile",
      signature: "quantile(lo: number, hi: number, k: number): number",
      doc: "The 0-based k-th smallest symbol in sequence[lo, hi).",
      params: [
        { name: "lo", type: "number", required: true, kind: "integer", placeholder: "0", description: "Range start (inclusive)." },
        { name: "hi", type: "number", required: true, kind: "integer", placeholder: "16", description: "Range end (exclusive)." },
        { name: "k", type: "number", required: true, kind: "integer", placeholder: "7", description: "0-based rank inside the range." },
      ],
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const k = arg<number>(args, 2, "k");
        const result = tree.quantile(lo, hi, k);
        probe.remember(tree, {
          kind: "quantile",
          text: `quantile(${lo}, ${hi}, ${k}) = ${result}`,
          steps: quantilePath(levelsOf(tree), tree.length, tree.alphabetSize, lo, hi, k),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "access",
      signature: "access(i: number): number",
      doc: "The symbol at position `i`.",
      params: [{ name: "i", type: "number", required: true, kind: "integer", placeholder: "0", description: "Position." }],
      invoke: (tree, args) => {
        const index = arg<number>(args, 0, "i");
        const result = tree.access(index);
        probe.remember(tree, { kind: "access", text: `access(${index}) = ${result}`, steps: [] });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "select",
      signature: "select(symbol: number, k: number): number | undefined",
      doc: "Position of the k-th occurrence of `symbol`, or undefined past the end.",
      params: [
        { name: "symbol", type: "number", required: true, kind: "integer", placeholder: "3", description: "Symbol in range." },
        { name: "k", type: "number", required: true, kind: "integer", placeholder: "0", description: "0-based occurrence." },
      ],
      invoke: (tree, args) => {
        const symbol = arg<number>(args, 0, "symbol");
        const k = arg<number>(args, 1, "k");
        const result = tree.select(symbol, k);
        probe.remember(tree, { kind: "select", text: `select(${symbol}, ${k}) = ${String(result)}`, steps: [] });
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
      invoke: (tree, args) => {
        const lo = arg<number>(args, 0, "lo");
        const hi = arg<number>(args, 1, "hi");
        const minSymbol = arg<number>(args, 2, "minSymbol");
        const maxSymbol = arg<number>(args, 3, "maxSymbol");
        const result = tree.rangeCount(lo, hi, minSymbol, maxSymbol);
        probe.remember(tree, {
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
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join(" ") : String(value)),
    },
    {
      name: "length",
      signature: "get length(): number",
      doc: "Sequence length.",
      invoke: (tree) => tree.length,
      resultKind: "number",
    },
    {
      name: "alphabetSize",
      signature: "get alphabetSize(): number",
      doc: "Symbol universe size.",
      invoke: (tree) => tree.alphabetSize,
      resultKind: "number",
    },
    {
      name: "bitSize",
      signature: "get bitSize(): number",
      doc: "All level bit vectors plus their rank/select directories, in bits.",
      invoke: (tree) => tree.bitSize,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check every level's rank/select vector against the reconstructed sequence.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the sequence as JSON (the encoding is rebuilt on deserialize).",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromSequence",
      signature: "static fromSequence(sequence, alphabetSize): WaveletTree",
      doc: "Build from a symbol sequence over [0, alphabetSize).",
      params: [
        { name: "sequence", type: "number[]", required: true, kind: "json", placeholder: "[3,1,4,1,5,9]", description: "JSON array of symbols." },
        { name: "alphabetSize", type: "number", required: true, kind: "integer", placeholder: "10", description: "Symbol universe size." },
      ],
      invoke: (args) => WaveletTree.fromSequence(args[0] as number[], arg<number>(args, 1, "alphabetSize")),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): WaveletTree",
      doc: "Rebuild from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"WaveletTree",...}',
          description: "Serialized wavelet-tree record.",
        },
      ],
      invoke: (args) => WaveletTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Level bit vectors + query path",
    note: "Real structure: every level row is the live `_levels[i]` rank/select vector; the path is replayed with the same rank arithmetic the library's quantile/rank use, and the query result is the method's return value. The tree's node boundaries are concatenation intervals, shown as the hot/normal/dim partition inside each row.",
    render(host, tree) {
      paint(host, tree);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const levels = levelsOf(tree);
    const current = probe.recall(tree);
    return [
      { label: "length", value: String(tree.length) },
      { label: "alphabet", value: String(tree.alphabetSize) },
      { label: "levels", value: String(levels.length), hint: "⌈log2 alphabetSize⌉" },
      { label: "space", value: `${tree.bitSize} bits`, hint: bitsPerElement(tree.bitSize, Math.max(1, tree.length)) },
      { label: "last query", value: current?.text ?? "—" },
      { label: "path depth", value: String(current?.steps.length ?? 0) },
    ];
  },
});
