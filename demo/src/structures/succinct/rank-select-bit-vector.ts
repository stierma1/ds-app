/**
 * PHASE 7 — RankSelectBitVector adapter (id `rank-select-bit-vector`).
 *
 * The structure IS the directory. The page reads the real `_words` (32-bit
 * little-endian words), `_superRank` (absolute ones per 65536-bit superblock),
 * `_blockRank` (16-bit ones relative to the superblock per 256-bit block) and
 * the sampled select positions, then draws the popcount blocks a rank/select
 * probe actually reads. With a demo-sized vector there is exactly one
 * superblock and one or two blocks, so the page says that out loud rather than
 * inventing a deeper directory.
 */
import { RankSelectBitVector } from "@ds/succinct/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { createQueryMemory } from "../interval-trees/shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import {
  bitsPerElement,
  renderBitStrip,
} from "./shared.ts";
import type { ParamDescriptor } from "../../registry/types.ts";

const WORD_BITS = 32;
const BLOCK_BITS = 256;
const SUPER_BITS = 65536;
const SEED_LENGTH = 320;

interface Probe {
  kind: "rank" | "select";
  bit: 0 | 1;
  /** `i` for rank, `k` for select. */
  argument: number;
  result: number | undefined;
  /** Bit range the probe's block scan covers. */
  scanFrom: number;
  scanTo: number;
  block: number;
}

const probe = createQueryMemory<Probe>();

const BIT_PARAM: ParamDescriptor = {
  name: "bit",
  type: "0 | 1",
  required: false,
  kind: "enum",
  default: "1",
  choices: [
    { label: "1 (ones)", value: "1" },
    { label: "0 (zeros)", value: "0" },
  ],
  parse: (raw) => (raw === "0" ? 0 : 1),
  description: "Which bit value to count; defaults to 1.",
};

function popcount(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

interface BitView {
  _length: number;
  _words: Uint32Array;
  _superRank: Uint32Array;
  _blockRank: Uint16Array;
  _oneSamples: Uint32Array;
  _zeroSamples: Uint32Array;
}

function viewOf(vector: object): BitView {
  return vector as unknown as BitView;
}

function hex(word: number): string {
  return `0x${(word >>> 0).toString(16).padStart(8, "0")}`;
}

function paint(host: HTMLElement, vector: RankSelectBitVector): void {
  host.replaceChildren();
  const view = viewOf(vector);
  const bits = vector.toArray();
  const probeNow = probe.recall(vector);
  const words = view._words;
  const wordCount = words.length;
  const blockCount = Math.ceil(bits.length / BLOCK_BITS);
  const superCount = Math.max(1, Math.ceil(bits.length / SUPER_BITS));

  const scannedWords = new Set<number>();
  if (probeNow !== undefined) {
    const first = Math.floor(probeNow.scanFrom / WORD_BITS);
    const last = Math.floor(Math.max(probeNow.scanFrom, probeNow.scanTo - 1) / WORD_BITS);
    for (let word = first; word <= last; word++) scannedWords.add(word);
  }

  const stripHost = document.createElement("div");
  host.append(stripHost);
  renderBitStrip(stripHost, bits, {
    perRow: 32,
    tickEvery: 8,
    caption:
      probeNow === undefined
        ? `${bits.length} bits in ${wordCount} packed 32-bit words · ${vector.ones} ones · click a rank/select method to light up the directory it reads`
        : probeNow.kind === "rank"
          ? `rank(${probeNow.argument}, ${probeNow.bit}) = ${String(probeNow.result)} · hot bits are inside the scanned block prefix, dim bits are skipped`
          : `select(${probeNow.argument}, ${probeNow.bit}) = ${String(probeNow.result)} · the hot cell is the answer, good cells are the block the directory narrowed to`,
    tone: (index) => {
      if (probeNow === undefined) return "normal";
      if (probeNow.kind === "rank") {
        if (index < probeNow.scanFrom) return "dim";
        return index < probeNow.scanTo ? "hot" : "dim";
      }
      if (index === probeNow.result) return "hot";
      return index >= probeNow.scanFrom && index < probeNow.scanTo ? "good" : "dim";
    },
  });

  const wordRows: CellRowSpec[] = [];
  let cumulative = 0;
  for (let word = 0; word < wordCount; word++) {
    const value = words[word] as number;
    const ones = popcount(value);
    const before = cumulative;
    cumulative += ones;
    const tone = scannedWords.has(word) ? ("hot" as const) : word === 0 || true ? ("normal" as const) : ("dim" as const);
    wordRows.push({
      label: `w${word}`,
      cells: [
        { text: hex(value), tone, title: `bits ${word * 32}…${word * 32 + 31} (least significant bit first)` },
        { text: `pop ${ones}`, tone, title: "popcount of this word — the unit rank scans" },
        { text: `≤ ${before + ones}`, tone: word === Math.floor((probeNow?.scanTo ?? -1) / 32) ? ("good" as const) : ("dim" as const), title: "ones in [0, end of this word)" },
      ],
    });
  }

  const directoryRows: CellRowSpec[] = [
    {
      label: "superblock",
      cells: Array.from({ length: superCount }, (_unused, index) => ({
        text: `#${index} abs ${view._superRank[index] ?? 0}`,
        tone: probeNow !== undefined && Math.floor(probeNow.scanFrom / SUPER_BITS) === index ? ("hot" as const) : ("normal" as const),
        title: "absolute ones before this 65536-bit superblock",
      })),
    },
    {
      label: "block",
      cells: Array.from({ length: blockCount }, (_unused, index) => ({
        text: `#${index} +${view._blockRank[index] ?? 0}`,
        tone: probeNow !== undefined && probeNow.block === index ? ("hot" as const) : ("normal" as const),
        title: "ones before this 256-bit block, relative to its superblock (16-bit field)",
      })),
    },
    {
      label: "select samples",
      cells: [
        { text: `ones every 8192 → ${view._oneSamples.length}`, tone: "dim" as const },
        { text: `zeros every 8192 → ${view._zeroSamples.length}`, tone: "dim" as const },
        {
          text:
            probeNow?.kind === "select"
              ? `sample ${Math.floor(probeNow.argument / 8192)}`
              : "—",
          tone: probeNow?.kind === "select" ? ("hot" as const) : ("dim" as const),
        },
      ],
    },
  ];

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption: `directory · rank(i) = superRank[i >> 16] + blockRank[i >> 8] + popcount(word & mask) · select(k) binary-searches blockRank inside one 8192-occurrence sample and scans ≤ 8 words · ${bitsPerElement(vector.bitSize, vector.length)} including directories`,
    rows: [...directoryRows, ...wordRows],
    colLabels: ["absolute base", "relative base", "value"],
    minWidth: 520,
    cellWidth: 92,
  });
}

export const rankSelectBitVector = defineStructure<RankSelectBitVector>({
  meta: {
    id: "rank-select-bit-vector",
    name: "RankSelectBitVector",
    module: "succinct",
    phase: 7,
    family: "Rank/select bit vector",
    summary:
      "A static bit sequence stored in 32-bit words with a two-level rank directory and sampled select positions, answering rank in O(1) and select in O(log n) worst case.",
    useCases:
      "Rank/select is the substrate of compressed indexes: wavelet trees, LOUDS/BP trees, Elias–Fano lists and FM-indexes all reduce to 'how many ones before i' and 'where is the k-th one'. It is also directly useful for sparse bitsets, columnar null masks and inverted-list skip data. The trade-off against a plain bitset is roughly 7% extra space for the directory in exchange for rank/select in constant or polylog time instead of a linear scan; against a sorted integer array it is ~n bits instead of 32n bits but answers membership and order statistics instead of equality search. Reach for it when the bit vector is large, static, and queried far more often than built.",
    complexity: [
      { operation: "get(i) / word(w)", bound: "O(1)" },
      { operation: "rank(i, bit)", bound: "O(1)", note: "two directory reads plus ≤ 8 popcounts" },
      { operation: "select(k, bit)", bound: "O(log n) worst case", note: "O(1) when occurrences are dense" },
      { operation: "space", bound: "n + o(n) bits", note: "≈ 7% overhead: 16 bits per 256-bit block, 32 bits per superblock and per 8192 sampled occurrences" },
      { operation: "build", bound: "O(n)" },
      { operation: "ones / zeros / length", bound: "O(1)" },
    ],
    caveats: [
      "The vector is static: there is no set/clear. Rebuild with fromBits/fromWords to change it.",
      "With a demo-sized vector there is one 65536-bit superblock and one or two 256-bit blocks, so the directory looks nearly empty; the word rows are where the popcount work is visible.",
      "`select` returns `undefined` past the last occurrence and throws on a negative k; `rank` accepts i = length but nothing larger.",
      "The space bound is asymptotic: `bitSize` rounds the packed words up to 32 bits and the directory fields are fixed-width, so tiny vectors look expensive per bit.",
    ],
    tags: ["succinct", "rank", "select", "popcount", "bit vector", "compressed index"],
  },

  factory: {
    create: (ctx) => {
      let state = (ctx.seed ^ 0x51ed_2701) >>> 0;
      const bits: number[] = [];
      let ones = 0;
      for (let index = 0; index < SEED_LENGTH; index++) {
        state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
        const bit = (state >>> 16) % 100 < 52 ? 1 : 0;
        ones += bit;
        bits.push(bit);
      }
      // Guarantee a queryable spread of both values.
      bits[0] = 1;
      bits[SEED_LENGTH - 1] = 0;
      bits[255] = 1;
      bits[256] = 1;
      if (ones === 0) bits[1] = 1;
      const vector = RankSelectBitVector.fromBits(bits);
      probe.remember(vector, {
        kind: "rank",
        bit: 1,
        argument: 190,
        result: vector.rank(190, 1),
        scanFrom: Math.floor(190 / BLOCK_BITS) * BLOCK_BITS,
        scanTo: 190,
        block: Math.floor(190 / BLOCK_BITS),
      });
      return vector;
    },
    initialState:
      "320 seeded bits (~52% ones) → 10 packed words, 2 rank blocks and 1 superblock. The first paint shows rank(190, 1) and the exact block prefix it popcounts.",
  },

  methods: [
    {
      name: "rank",
      signature: "rank(i: number, bit?: 0 | 1): number",
      doc: "Count `bit` in the half-open prefix [0, i) using the superblock and block directories.",
      params: [
        { name: "i", type: "number", required: true, kind: "integer", placeholder: "190", description: "Prefix length; 0…length." },
        BIT_PARAM,
      ],
      invoke: (vector, args) => {
        const index = arg<number>(args, 0, "i");
        const bit = ((args[1] as number | undefined) ?? 1) as 0 | 1;
        const result = vector.rank(index, bit);
        probe.remember(vector, {
          kind: "rank",
          bit,
          argument: index,
          result,
          scanFrom: Math.floor(index / BLOCK_BITS) * BLOCK_BITS,
          scanTo: index,
          block: Math.floor(index / BLOCK_BITS),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "select",
      signature: "select(k: number, bit?: 0 | 1): number | undefined",
      doc: "Position of the k-th occurrence of `bit` (0-based), or undefined past the end.",
      params: [
        { name: "k", type: "number", required: true, kind: "integer", placeholder: "40", description: "0-based occurrence index." },
        BIT_PARAM,
      ],
      invoke: (vector, args) => {
        const k = arg<number>(args, 0, "k");
        const bit = ((args[1] as number | undefined) ?? 1) as 0 | 1;
        const result = vector.select(k, bit);
        const position = result ?? 0;
        probe.remember(vector, {
          kind: "select",
          bit,
          argument: k,
          result,
          scanFrom: Math.floor(position / BLOCK_BITS) * BLOCK_BITS,
          scanTo: Math.floor(position / BLOCK_BITS) * BLOCK_BITS + BLOCK_BITS,
          block: Math.floor(position / BLOCK_BITS),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "get",
      signature: "get(i: number): 0 | 1",
      doc: "The bit at `i`.",
      params: [{ name: "i", type: "number", required: true, kind: "integer", placeholder: "17", description: "Bit index." }],
      invoke: (vector, args) => vector.get(arg<number>(args, 0, "i")),
      resultKind: "number",
    },
    {
      name: "word",
      signature: "word(wordIndex: number): number",
      doc: "The packed 32-bit word at `wordIndex` (least significant bit first).",
      params: [{ name: "wordIndex", type: "number", required: true, kind: "integer", placeholder: "0", description: "Word index." }],
      invoke: (vector, args) => `0x${(vector.word(arg<number>(args, 0, "wordIndex")) >>> 0).toString(16).padStart(8, "0")}`,
      resultKind: "string",
    },
    {
      name: "toArray",
      signature: "toArray(): (0 | 1)[]",
      doc: "Expand to a fresh 0/1 array.",
      invoke: (vector) => vector.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join("") : String(value)),
    },
    {
      name: "length",
      signature: "get length(): number",
      doc: "Number of bits.",
      invoke: (vector) => vector.length,
      resultKind: "number",
    },
    {
      name: "ones",
      signature: "get ones(): number",
      doc: "Number of one bits.",
      invoke: (vector) => vector.ones,
      resultKind: "number",
    },
    {
      name: "zeros",
      signature: "get zeros(): number",
      doc: "Number of zero bits.",
      invoke: (vector) => vector.zeros,
      resultKind: "number",
    },
    {
      name: "bitSize",
      signature: "get bitSize(): number",
      doc: "Packed bits plus every directory field, in bits.",
      invoke: (vector) => vector.bitSize,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the packed words, every directory entry and both select samples against a linear recount.",
      invoke: (vector) => vector.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the bits as JSON.",
      invoke: (vector) => vector.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromBits",
      signature: "static fromBits(bits: Iterable<number>): RankSelectBitVector",
      doc: "Build from 0/1 values.",
      params: [
        {
          name: "bits",
          type: "number[]",
          required: true,
          kind: "json",
          placeholder: "[1,0,1,1,0]",
          description: "JSON array of 0/1 values.",
        },
      ],
      invoke: (args) => RankSelectBitVector.fromBits(args[0] as number[]),
      returnsInstance: true,
    },
    {
      name: "fromWords",
      signature: "static fromWords(words: ArrayLike<number>, length: number): RankSelectBitVector",
      doc: "Build from packed little-endian 32-bit words.",
      params: [
        { name: "words", type: "number[]", required: true, kind: "json", placeholder: "[5, 9]", description: "JSON array of 32-bit words." },
        { name: "length", type: "number", required: true, kind: "integer", placeholder: "64", description: "Total bit count." },
      ],
      invoke: (args) => RankSelectBitVector.fromWords(args[0] as number[], arg<number>(args, 1, "length")),
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): RankSelectBitVector",
      doc: "Restore a vector from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RankSelectBitVector",...}',
          description: "Serialized bit-vector record.",
        },
      ],
      invoke: (args) => RankSelectBitVector.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Bits + real rank directory",
    note: "Real structure: bits, words, superblock ranks, block ranks and sampling lengths all come from the live `_words`/`_superRank`/`_blockRank` fields. The probe's scanned range is computed from the same block arithmetic the library uses; the answer itself is the method's return value.",
    render(host, vector) {
      paint(host, vector);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (vector) => {
    const view = viewOf(vector);
    const now = probe.recall(vector);
    return [
      { label: "length", value: `${vector.length} bits` },
      { label: "ones / zeros", value: `${vector.ones} / ${vector.zeros}` },
      { label: "words", value: String(view._words.length), hint: "32-bit little-endian, low bit is index 0" },
      { label: "blocks", value: String(view._blockRank.length), hint: "256-bit blocks, 16-bit relative ranks" },
      { label: "superblocks", value: String(view._superRank.length), hint: "65536-bit absolute ranks" },
      { label: "space", value: `${vector.bitSize} bits`, hint: bitsPerElement(vector.bitSize, Math.max(1, vector.length)) },
      {
        label: "last probe",
        value: now === undefined
          ? "—"
          : `${now.kind}(${now.argument}${now.kind === "rank" ? `, i=${now.argument}` : ""}) = ${String(now.result)}`,
        hint: now === undefined ? "run rank or select" : `scanned bits ${now.scanFrom}…${now.scanTo}`,
      },
    ];
  },
});
