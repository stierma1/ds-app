/**
 * PHASE 7 — EliasFanoSequence adapter (id `elias-fano-sequence`).
 *
 * Reads the real encoding: `_high` is a rank/select bit vector holding each
 * value's high bits in unary, `_lowValues` packs the fixed-width low bits, and
 * `_lowBits` says how wide they are. The page decodes the packed lows and shows
 * the bucket structure, then lights up the one high bucket a rank/select/
 * predecessor probe touches.
 */
import { EliasFanoSequence } from "@ds/succinct/index.ts";
import type { RankSelectBitVector } from "@ds/succinct/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { createQueryMemory } from "../interval-trees/shared.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import { bitsPerElement, renderBitStrip } from "./shared.ts";

interface View {
  _length: number;
  _universe: number;
  _lowBits: number;
  _scale: number;
  _highLength: number;
  _high: RankSelectBitVector;
  _lowValues: Uint32Array;
}

interface Probe {
  kind: "get" | "select" | "rank" | "lowerBound" | "predecessor" | "successor";
  text: string;
  /** High bucket the probe reads, or null when the answer is out of range. */
  bucket: number | null;
}

const probe = createQueryMemory<Probe>();

function viewOf(sequence: object): View {
  return sequence as unknown as View;
}

/** Decode the low `l` bits of value `index` from the packed words. */
function lowAt(view: View, index: number): number {
  const width = view._lowBits;
  if (width === 0) return 0;
  const bit = index * width;
  const word = bit >>> 5;
  const offset = bit & 31;
  let value = (view._lowValues[word] ?? 0) >>> offset;
  if (offset + width > 32) {
    const next = view._lowValues[word + 1] ?? 0;
    value = (value | (next << (32 - offset))) >>> 0;
  }
  return value & (2 ** width - 1);
}

/** Decode the high part: `select_high(i) - i`. */
function highAt(view: View, index: number): number {
  return (view._high.select(index) as number) - index;
}

function bucketOf(view: View, value: number): number {
  return Math.floor(value / view._scale);
}

function bucketMap(view: View, values: readonly number[]): Map<number, number[]> {
  const buckets = new Map<number, number[]>();
  for (let index = 0; index < values.length; index++) {
    const bucket = bucketOf(view, values[index] as number);
    const list = buckets.get(bucket) ?? [];
    list.push(index);
    buckets.set(bucket, list);
  }
  return buckets;
}

function paint(host: HTMLElement, sequence: EliasFanoSequence): void {
  host.replaceChildren();
  const view = viewOf(sequence);
  const values = sequence.toArray();
  const current = probe.recall(sequence);
  const buckets = bucketMap(view, values);
  const active = current?.bucket ?? null;
  const activeIndices = active === null ? [] : (buckets.get(active) ?? []);
  const activePositions = new Set(activeIndices.map((index) => (active ?? 0) + index));

  const lowBits = values.map((_value, index) => lowAt(view, index));
  const width = Math.max(1, view._lowBits);

  const valueRows: CellRowSpec[] = [
    {
      label: "value",
      cells: values.map((value, index) => ({
        text: String(value),
        tone: index === 0 || activeIndices.includes(index) ? ("hot" as const) : ("normal" as const),
        title: `value[${index}] = ${value} = high ${highAt(view, index)} · 2^${view._lowBits} + low ${lowAt(view, index)}`,
      })),
    },
    {
      label: "high g",
      cells: values.map((_value, index) => ({
        text: String(highAt(view, index)),
        tone: activeIndices.includes(index) ? ("hot" as const) : ("normal" as const),
        title: `high part = floor(value / 2^${view._lowBits}); the bucket index`,
      })),
    },
    {
      label: `low (${view._lowBits}b)`,
      cells: lowBits.map((low, index) => ({
        text: low.toString(2).padStart(width, "0"),
        tone: activeIndices.includes(index) ? ("hot" as const) : ("dim" as const),
        title: `packed low ${view._lowBits} bits, decoded from _lowValues`,
      })),
    },
    {
      label: "position",
      cells: values.map((_value, index) => ({
        text: `s${index}=${(view._high.select(index) as number)}`,
        tone: "dim" as const,
        title: `select_high(${index}) → high part = position − index = ${highAt(view, index)}`,
      })),
    },
  ];

  const tableHost = document.createElement("div");
  host.append(tableHost);
  renderCells(tableHost, {
    caption: `Elias–Fano · m=${view._length}, U=${view._universe}, l=⌊log2(U/m)⌋=${view._lowBits} · value = (select_high(i) − i)·2^l + low(i) · space ${sequence.bitSize} bits (${bitsPerElement(sequence.bitSize, Math.max(1, view._length))})`,
    rows: valueRows,
    colLabels: values.map((_value, index) => String(index)),
    minWidth: 620,
    cellWidth: 48,
  });

  const stripHost = document.createElement("div");
  host.append(stripHost);
  renderBitStrip(stripHost, view._high.toArray(), {
    perRow: 32,
    tickEvery: 4,
    caption: `high part as unary: a 1 at position (g + i) says value i lives in high bucket g · ${view._highLength} bits for ${view._length} values and ${view._universe} possible values${active === null ? "" : ` · bucket ${active} is hot (${activeIndices.length} value${activeIndices.length === 1 ? "" : "s"})`}`,
    tone: (index) => (activePositions.has(index) ? "hot" : "normal"),
  });

  const bucketRows: CellRowSpec[] = [];
  for (const [bucket, indices] of [...buckets.entries()].sort((a, b) => a[0] - b[0])) {
    bucketRows.push({
      label: `g${bucket}`,
      cells: indices.map((index) => ({
        text: `#${index}:${values[index]}`,
        tone: bucket === active ? ("hot" as const) : ("normal" as const),
        title: `values in high bucket ${bucket}: indices ${indices.join(", ")}`,
      })),
    });
  }

  const bucketHost = document.createElement("div");
  host.append(bucketHost);
  renderCells(bucketHost, {
    caption: `high buckets · a probe computes g = x >> ${view._lowBits}, jumps to that bucket and binary-searches only its values (≤ 2^l of them)`,
    rows: bucketRows,
    minWidth: 420,
    cellWidth: 72,
  });
}

export const eliasFanoSequence = defineStructure<EliasFanoSequence>({
  meta: {
    id: "elias-fano-sequence",
    name: "EliasFanoSequence",
    module: "succinct",
    phase: 7,
    family: "Elias–Fano monotone sequence",
    summary:
      "A static strictly increasing integer sequence split into unary high bits (a rank/select vector) and packed low bits, giving O(1) get/select and O(log(U/m)) rank with near-optimal space.",
    useCases:
      "Elias–Fano is the posting-list and inverted-index workhorse: sorted document ids, sorted term ids in a column store, or any monotone sequence that must support predecessor/successor and rank without materialising 32 bits per value. Space is m·log(U/m) + 2m + o(m) bits, so a list of m ids drawn from a universe U shrinks dramatically when U/m is small — the trade-off against a plain sorted array is a bit-packed, rank/select-mediated layout that is slower to scan but often 4–8× smaller. Against a compressed posting list with delta+varint coding, Elias–Fano keeps random access and predecessor queries instead of sequential decode. Prefer it for immutable lists queried by position or by value range; reach for a B-tree when the list changes.",
    complexity: [
      { operation: "get(i) / select(k)", bound: "O(1)", note: "one select on the high bit vector plus a packed low read" },
      { operation: "rank(x) / lowerBound(x)", bound: "O(log(U/m))", note: "locate the high bucket, binary-search only that bucket" },
      { operation: "predecessor / successor", bound: "O(log(U/m))" },
      { operation: "space", bound: "m·log(U/m) + 2m + o(m) bits", note: "low part m·l bits, high part ≤ m + U/2^l bits" },
      { operation: "build", bound: "O(m + U/2^l) = O(m)" },
    ],
    caveats: [
      "The sequence must be strictly increasing; equal or decreasing values throw RangeError.",
      "Values must fit in an unsigned 32-bit integer, and `universe` must be strictly greater than the largest value.",
      "The structure is static: inserts and deletes mean rebuilding.",
      "The high-bit vector's directory is included in `bitSize`; on tiny sequences the fixed-width directory dominates the asymptotic bound.",
    ],
    tags: ["succinct", "elias fano", "monotone sequence", "rank select", "predecessor", "inverted index"],
  },

  factory: {
    create: (ctx) => {
      let state = (ctx.seed ^ 0x7a1f_3c05) >>> 0;
      const picked = new Set<number>();
      while (picked.size < 12) {
        state = (Math.imul(state, 1_664_525) + 1_013_904_223) >>> 0;
        picked.add((state >>> 8) % 300);
      }
      const values = [...picked].sort((a, b) => a - b);
      const sequence = EliasFanoSequence.fromSequence(values, 320);
      const view = viewOf(sequence);
      const target = values[7] as number;
      probe.remember(sequence, {
        kind: "rank",
        text: `rank(${target}) = ${sequence.rank(target)}`,
        bucket: bucketOf(view, target),
      });
      return sequence;
    },
    initialState:
      "12 seeded values sorted strictly increasing in [0, 300), encoded with U = 320 (l = 4 low bits, 32 high bits). First paint probes rank at the 8th value and highlights its high bucket.",
  },

  methods: [
    {
      name: "get",
      signature: "get(index: number): number",
      doc: "The value at `index`, from its high bucket and packed low bits.",
      params: [{ name: "index", type: "number", required: true, kind: "integer", placeholder: "7", description: "0-based index." }],
      invoke: (sequence, args) => {
        const index = arg<number>(args, 0, "index");
        const result = sequence.get(index);
        probe.remember(sequence, { kind: "get", text: `get(${index}) = ${result}`, bucket: bucketOf(viewOf(sequence), result) });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "select",
      signature: "select(k: number): number | undefined",
      doc: "The k-th value, or undefined past the end.",
      params: [{ name: "k", type: "number", required: true, kind: "integer", placeholder: "3", description: "0-based rank." }],
      invoke: (sequence, args) => {
        const k = arg<number>(args, 0, "k");
        const result = sequence.select(k);
        probe.remember(sequence, {
          kind: "select",
          text: `select(${k}) = ${String(result)}`,
          bucket: result === undefined ? null : bucketOf(viewOf(sequence), result),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "rank",
      signature: "rank(value: number): number",
      doc: "Number of stored values ≤ `value`.",
      params: [{ name: "value", type: "number", required: true, kind: "integer", placeholder: "150", description: "Value to rank." }],
      invoke: (sequence, args) => {
        const value = arg<number>(args, 0, "value");
        const result = sequence.rank(value);
        probe.remember(sequence, {
          kind: "rank",
          text: `rank(${value}) = ${result}`,
          bucket: bucketOf(viewOf(sequence), value),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "lowerBound",
      signature: "lowerBound(value: number): number",
      doc: "Index of the first value ≥ `value`.",
      params: [{ name: "value", type: "number", required: true, kind: "integer", placeholder: "150", description: "Value to locate." }],
      invoke: (sequence, args) => {
        const value = arg<number>(args, 0, "value");
        const result = sequence.lowerBound(value);
        probe.remember(sequence, {
          kind: "lowerBound",
          text: `lowerBound(${value}) = ${result}`,
          bucket: bucketOf(viewOf(sequence), value),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "predecessor",
      signature: "predecessor(value: number): number | undefined",
      doc: "Largest stored value ≤ `value`, or undefined.",
      params: [{ name: "value", type: "number", required: true, kind: "integer", placeholder: "150", description: "Probe value." }],
      invoke: (sequence, args) => {
        const value = arg<number>(args, 0, "value");
        const result = sequence.predecessor(value);
        probe.remember(sequence, {
          kind: "predecessor",
          text: `predecessor(${value}) = ${String(result)}`,
          bucket: result === undefined ? null : bucketOf(viewOf(sequence), result),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "successor",
      signature: "successor(value: number): number | undefined",
      doc: "Smallest stored value ≥ `value`, or undefined.",
      params: [{ name: "value", type: "number", required: true, kind: "integer", placeholder: "150", description: "Probe value." }],
      invoke: (sequence, args) => {
        const value = arg<number>(args, 0, "value");
        const result = sequence.successor(value);
        probe.remember(sequence, {
          kind: "successor",
          text: `successor(${value}) = ${String(result)}`,
          bucket: result === undefined ? null : bucketOf(viewOf(sequence), result),
        });
        return result;
      },
      resultKind: "number",
    },
    {
      name: "toArray",
      signature: "toArray(): number[]",
      doc: "Decode every value.",
      invoke: (sequence) => sequence.toArray(),
      resultKind: "list",
      formatResult: (value) => (Array.isArray(value) ? value.join(", ") : String(value)),
    },
    {
      name: "length",
      signature: "get length(): number",
      doc: "Number of stored values.",
      invoke: (sequence) => sequence.length,
      resultKind: "number",
    },
    {
      name: "universe",
      signature: "get universe(): number",
      doc: "Declared universe bound U.",
      invoke: (sequence) => sequence.universe,
      resultKind: "number",
    },
    {
      name: "bitSize",
      signature: "get bitSize(): number",
      doc: "High vector plus packed low words, in bits.",
      invoke: (sequence) => sequence.bitSize,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check monotonicity, the universe bound and the high/low encoding against a decode.",
      invoke: (sequence) => sequence.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the source sequence as JSON (the encoding is rebuilt on deserialize).",
      invoke: (sequence) => sequence.serialize(),
      resultKind: "string",
    },
  ],

  statics: [
    {
      name: "fromSequence",
      signature: "static fromSequence(sequence, universe?): EliasFanoSequence",
      doc: "Build from a strictly increasing sequence; universe defaults to last + 1.",
      params: [
        { name: "sequence", type: "number[]", required: true, kind: "json", placeholder: "[3,5,9,12]", description: "Strictly increasing JSON numbers." },
        { name: "universe", type: "number", required: false, kind: "integer", placeholder: "(last + 1)", description: "Upper bound U, strictly above the largest value." },
      ],
      invoke: (args) => {
        const universe = args[1] as number | undefined;
        return EliasFanoSequence.fromSequence(args[0] as number[], universe);
      },
      returnsInstance: true,
    },
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): EliasFanoSequence",
      doc: "Rebuild from serialize() output.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"EliasFanoSequence",...}',
          description: "Serialized Elias–Fano record.",
        },
      ],
      invoke: (args) => EliasFanoSequence.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Low bits + unary high buckets",
    note: "Real structure: high bits come from `_high`, the packed words and width from `_lowValues`/`_lowBits`; the low values are decoded from those words in the adapter. The highlighted bucket is the one the last probe's g = x >> l selects; the result is the method's return value.",
    render(host, sequence) {
      paint(host, sequence);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (sequence) => {
    const view = viewOf(sequence);
    const current = probe.recall(sequence);
    return [
      { label: "length", value: String(view._length) },
      { label: "universe", value: String(view._universe) },
      { label: "low bits / value", value: String(view._lowBits), hint: `⌊log2(U/m)⌋ = ${Math.floor(Math.log2(view._universe / Math.max(1, view._length)))}` },
      { label: "high bits", value: String(view._highLength) },
      { label: "space", value: `${sequence.bitSize} bits`, hint: bitsPerElement(sequence.bitSize, Math.max(1, view._length)) },
      { label: "last probe", value: current?.text ?? "—", hint: current?.bucket == null ? "no bucket selected" : `bucket ${current.bucket}` },
    ];
  },
});
