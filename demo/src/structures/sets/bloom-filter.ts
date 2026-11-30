/**
 * The Bloom filter family — BloomFilter, PartitionedBloomFilter, CountingBloomFilter and
 * ScalableBloomFilter in one adapter file, mirroring the library's own `src/sets/bloom-filter.ts`.
 *
 * None of the four is a Container: no toArray(), no iterator, so every adapter sets
 * `meta.state: "plain"` and the State panel shows derived state only.
 *
 * Honesty rules this file follows:
 * - The bit words / counters / stage list come from `serialize()`, i.e. the real storage. Nothing
 *   is re-hashed or re-derived from the inserted strings.
 * - The k marked positions come from the instance's own `positions()` generator, read defensively
 *   without mutating anything (the same read-only reach-through `sets/common.ts` uses for
 *   union-find internals). When it is unavailable the drawing simply shows no probe markers.
 * - Every strip is capped and says exactly which range it shows, so a large filter never looks
 *   empty just because it is too wide to draw.
 */
import {
  BloomFilter,
  CountingBloomFilter,
  PartitionedBloomFilter,
  ScalableBloomFilter,
} from "@ds/sets/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { hostWidth, htmlEl, svgEl, svgRoot, theme } from "../../viz/index.ts";
import { compose, fmt, gridBlock } from "./common.ts";

/* -------------------------------------------------------------------------- */
/* Seeded starting state                                                       */
/* -------------------------------------------------------------------------- */

/** Five short values: enough to collide a little, few enough to keep every drawing legible. */
const SEED_VALUES: readonly string[] = ["cat", "dog", "fox", "owl", "yak"];

const BLOOM_BITS = 64;
const BLOOM_HASHES = 3;
const PARTITION_BITS = 96;
const COUNTING_BITS = 64;
const SCALABLE_BITS = 64;
const SCALABLE_CAPACITY = 4;
/** Bits/counters drawn per filter (or per slice for the partitioned filter). */
const STRIP_CAP = 128;
const WORD_BITS = 32;

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

const filterValueParam: ParamDescriptor = {
  name: "value",
  type: "string",
  required: true,
  kind: "string",
  placeholder: "cat",
  description:
    "Filter values are strings, hashed byte-for-byte; an empty string is a valid (if strange) value. Note kind \"string\": there is no JSON parsing here.",
};

const serializedParam: ParamDescriptor = {
  name: "json",
  type: "string | object",
  required: true,
  kind: "string",
  placeholder: '{"type":"BloomFilter","version":1,"bits":64,...}',
  description:
    "Paste the output of serialize() as raw JSON text (or a JSON object literal); deserialize() accepts either.",
};

/* -------------------------------------------------------------------------- */
/* Last-operation record                                                       */
/* -------------------------------------------------------------------------- */

/**
 * What the last probe/mutation did, per instance. Keyed by instance so reset and "use as live"
 * start clean. `before`/`after` hold the value at each probe position (a bit 0/1, or a counter), so
 * the drawing can state exactly what changed instead of guessing.
 */
interface FilterOp {
  op: string;
  value?: string;
  probes: number[];
  before?: number[];
  after?: number[];
  result?: boolean;
  /** ScalableBloomFilter only: probe positions per stage. */
  stageProbes?: number[][];
  /** ScalableBloomFilter only: whether each stage alone reports a hit. */
  stageHits?: boolean[];
  extra?: string;
}

const OPS = new WeakMap<object, FilterOp>();

function recordOp(instance: object, op: FilterOp): void {
  OPS.set(instance, op);
}

function lastOp(instance: object): FilterOp | undefined {
  return OPS.get(instance);
}

/* -------------------------------------------------------------------------- */
/* Reading the real storage                                                    */
/* -------------------------------------------------------------------------- */

interface Serialized {
  serialize(): string;
}

function readRecord(instance: Serialized): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(instance.serialize());
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return parsed as Record<string, unknown>;
  } catch {
    return {};
  }
}

function toInt(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function wordArray(raw: unknown): number[] {
  return Array.isArray(raw) ? raw.map((word) => (typeof word === "number" ? word >>> 0 : 0)) : [];
}

/** The Uint32Array of a BloomFilter/PartitionedBloomFilter, as numbers. */
function readWords(filter: Serialized): number[] {
  return wordArray(readRecord(filter).words);
}

/** The Uint32Array of counters of a CountingBloomFilter, as numbers. */
function readCounters(filter: Serialized): number[] {
  const counters = readRecord(filter).counters;
  return Array.isArray(counters)
    ? counters.map((counter) => (typeof counter === "number" ? counter : 0))
    : [];
}

function bitAt(words: readonly number[], index: number): boolean {
  if (index < 0) return false;
  const word = words[Math.floor(index / WORD_BITS)];
  if (word === undefined) return false;
  return ((word >>> index % WORD_BITS) & 1) === 1;
}

function popcount(value: number): number {
  let x = value >>> 0;
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  return (Math.imul(x, 0x01010101) >>> 24) & 0xff;
}

function setBitCount(words: readonly number[]): number {
  return words.reduce((total, word) => total + popcount(word), 0);
}

/** Lowest set bit index, or -1. Used to slide a capped drawing window onto real data. */
function firstSetBit(words: readonly number[]): number {
  for (let index = 0; index < words.length; index += 1) {
    const word = words[index] >>> 0;
    if (word !== 0) return index * WORD_BITS + (31 - Math.clz32(word & -word));
  }
  return -1;
}

function firstNonZeroCounter(counters: readonly number[]): number {
  for (let index = 0; index < counters.length; index += 1) {
    if (counters[index] > 0) return index;
  }
  return -1;
}

interface BitWindow {
  start: number;
  shown: number;
  total: number;
}

/**
 * Pick the cap-sized window to draw. Start at bit 0; if that window holds nothing while the filter
 * does (possible for a grown scalable stage), slide to the window containing the first set bit.
 */
function bitWindow(words: readonly number[], total: number, cap: number): BitWindow {
  const shown = Math.min(total, cap);
  if (total <= cap) return { start: 0, shown, total };
  const first = firstSetBit(words);
  const start = first < 0 ? 0 : Math.min(Math.floor(first / cap) * cap, Math.max(0, total - shown));
  return { start, shown, total };
}

function counterWindow(counters: readonly number[], cap: number): BitWindow {
  const total = counters.length;
  const shown = Math.min(total, cap);
  if (total <= cap) return { start: 0, shown, total };
  const first = firstNonZeroCounter(counters);
  const start = first < 0 ? 0 : Math.min(Math.floor(first / cap) * cap, Math.max(0, total - shown));
  return { start, shown, total };
}

/* -------------------------------------------------------------------------- */
/* Probe positions                                                             */
/* -------------------------------------------------------------------------- */

/**
 * The k positions the filter itself computes for `value`, read through its own `positions()`
 * generator. That method is protected/private at the type level; it is called with the instance as
 * `this`, mutates nothing, and returns [] if the shape ever changes.
 */
function probePositions(filter: object, value: string): number[] {
  const candidate = filter as unknown as {
    positions?: (value: string) => IterableIterator<number>;
  };
  if (typeof candidate.positions !== "function") return [];
  try {
    return [...candidate.positions.call(filter, value)];
  } catch {
    return [];
  }
}

/** The live value at a position: a bit (0/1) or a counter. */
type ValueReader = (index: number) => number;

interface FilterIO<I> {
  /** Positions for `value`, in hash order. */
  positions(filter: I, value: string): number[];
  /** Reader over the current storage (bits, counters, ...). */
  reader(filter: I): ValueReader;
}

function capture<I extends object>(
  io: FilterIO<I>,
  filter: I,
  value: string,
): { probes: number[]; values: number[] } {
  const probes = io.positions(filter, value);
  const read = io.reader(filter);
  return { probes, values: probes.map((position) => read(position)) };
}

const bitIO: FilterIO<BloomFilter> = {
  positions: (filter, value) => probePositions(filter, value),
  reader: (filter) => {
    const words = readWords(filter);
    return (index) => (bitAt(words, index) ? 1 : 0);
  },
};

const counterIO: FilterIO<CountingBloomFilter> = {
  positions: (filter, value) => probePositions(filter, value),
  reader: (filter) => {
    const counters = readCounters(filter);
    return (index) => counters[index] ?? 0;
  },
};

/* -------------------------------------------------------------------------- */
/* Small DOM building blocks                                                   */
/* -------------------------------------------------------------------------- */

function toneStyle(tone: "hot" | "bad" | "good" | "dim"): string {
  const color =
    tone === "hot" ? theme.hot : tone === "bad" ? theme.bad : tone === "good" ? theme.good : theme.muted;
  const background =
    tone === "hot"
      ? theme.hotSoft
      : tone === "bad"
        ? theme.badSoft
        : tone === "good"
          ? theme.goodSoft
          : "rgba(255,255,255,0.03)";
  return `display:inline-flex;align-items:center;gap:5px;padding:3px 7px;margin:0 6px 6px 0;border-radius:6px;border:1px solid ${color};background:${background};color:${color};font:11px/1.4 ${theme.mono}`;
}

function chip(text: string, tone: "hot" | "bad" | "good" | "dim"): HTMLElement {
  return htmlEl("span", { text, attrs: { style: toneStyle(tone) } });
}

function chipRow(items: readonly { text: string; tone: "hot" | "bad" | "good" | "dim" }[]): HTMLElement {
  const row = htmlEl("div", { attrs: { style: "margin:8px 0 2px" } });
  for (const item of items) row.append(chip(item.text, item.tone));
  return row;
}

function statTiles(items: readonly { label: string; value: string; hint?: string }[]): HTMLElement {
  const row = htmlEl("div", {
    attrs: { style: "display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 4px" },
  });
  for (const item of items) {
    const tile = htmlEl("div", {
      attrs: {
        style: `min-width:92px;padding:6px 9px;border:1px solid ${theme.line};border-radius:7px;background:${theme.node}`,
      },
    });
    tile.append(
      htmlEl("div", {
        text: item.label,
        attrs: {
          style: `font:9px/1.4 ${theme.mono};text-transform:uppercase;letter-spacing:.06em;color:${theme.faint}`,
        },
      }),
      htmlEl("div", {
        text: item.value,
        attrs: { style: `font:600 14px/1.4 ${theme.mono};color:${theme.text}` },
      }),
    );
    if (item.hint !== undefined) tile.title = item.hint;
    row.append(tile);
  }
  return row;
}

/* -------------------------------------------------------------------------- */
/* Bit / counter strip                                                         */
/* -------------------------------------------------------------------------- */

interface StripSegment {
  /** Header line above the segment, e.g. "slice 0 · h0". Omitted for a single unlabelled strip. */
  label?: string;
  /** First absolute bit/counter index drawn in this segment. */
  start: number;
  /** How many cells this segment draws. */
  count: number;
}

interface StripOptions {
  segments: readonly StripSegment[];
  valueAt: (index: number) => number;
  probes: readonly number[];
  /** What the probes belong to, for tooltips: e.g. `has("cat")`. */
  probeLabel: string;
  /** Counters instead of bits: cell text is the count. */
  countMode?: boolean;
  note?: string;
}

/**
 * A wrapped bit/counter strip in SVG. Colour says: blue = set but not probed, amber = probed and
 * set, red = probed and clear (the proof of absence), grey = clear. In count mode every cell prints
 * its counter value, so a delete is visible as numbers going down.
 */
function renderStrip(host: HTMLElement, options: StripOptions): void {
  const width = Math.max(440, Math.min(hostWidth(host), 920));
  const gutter = options.countMode === true ? 54 : 46;
  const cell = options.countMode === true ? 26 : 17;
  const gap = 3;
  const cols = Math.max(6, Math.floor((width - gutter - 8) / (cell + gap)));
  const probeSet = new Set(options.probes);

  interface Planned {
    segment: StripSegment;
    rows: number;
    top: number;
  }
  let cursor = 6;
  const planned: Planned[] = [];
  for (const segment of options.segments) {
    const labelHeight = segment.label === undefined ? 0 : 15;
    const rows = Math.max(1, Math.ceil(segment.count / cols));
    planned.push({ segment, rows, top: cursor + labelHeight });
    cursor += labelHeight + rows * (cell + gap) + 12;
  }
  const height = cursor + (options.note === undefined ? 8 : 20);

  const svg = svgRoot(host, width, height);
  for (const item of planned) {
    const { segment, rows, top } = item;
    if (segment.label !== undefined) {
      svg.append(
        svgEl(
          "text",
          { x: 4, y: top - 5, fill: theme.muted, "font-family": theme.mono, "font-size": 9 },
          [segment.label],
        ),
      );
    }
    if (segment.count > 1) {
      for (let row = 0; row < rows; row += 1) {
        const first = segment.start + row * cols;
        if (first >= segment.start + segment.count) break;
        svg.append(
          svgEl(
            "text",
            {
              x: gutter - 7,
              y: top + row * (cell + gap) + cell / 2,
              "text-anchor": "end",
              "dominant-baseline": "middle",
              fill: theme.faint,
              "font-family": theme.mono,
              "font-size": 8,
            },
            [String(first)],
          ),
        );
      }
    }

    for (let offset = 0; offset < segment.count; offset += 1) {
      const index = segment.start + offset;
      const col = offset % cols;
      const row = Math.floor(offset / cols);
      const x = gutter + col * (cell + gap);
      const y = top + row * (cell + gap);
      const value = options.valueAt(index);
      const filled = value > 0;
      const probed = probeSet.has(index);

      const fill = probed
        ? filled
          ? theme.hotSoft
          : theme.badSoft
        : filled
          ? theme.accentSoft
          : theme.grid;
      const stroke = probed
        ? filled
          ? theme.hot
          : theme.bad
        : filled
          ? theme.accentLine
          : theme.line;

      const tooltip = `${options.countMode === true ? "counter" : "bit"} ${index} · ${
        options.countMode === true ? `count ${value}` : filled ? "set" : "clear"
      }${probed ? ` · probed by the last ${options.probeLabel}` : ""}`;
      let text = "";
      let textFill: string = theme.text;
      if (options.countMode === true) {
        text = String(value);
        textFill = probed && filled ? theme.hot : filled ? theme.text : theme.faint;
      } else if (filled) {
        text = "1";
        textFill = probed ? theme.text : theme.muted;
      } else if (probed) {
        text = "×";
        textFill = theme.bad;
      }
      const group = svgEl("g");
      group.append(
        svgEl(
          "rect",
          {
            x,
            y,
            width: cell,
            height: cell,
            rx: 3,
            fill,
            stroke,
            "stroke-width": probed ? 2 : 1,
          },
          [svgEl("title", {}, [tooltip])],
        ),
      );
      if (text !== "") {
        group.append(
          svgEl(
            "text",
            {
              x: x + cell / 2,
              y: y + cell / 2 + 0.5,
              "text-anchor": "middle",
              "dominant-baseline": "middle",
              fill: textFill,
              "font-family": theme.mono,
              "font-size": options.countMode === true ? 9 : 8.5,
              "font-weight": 600,
            },
            [text],
          ),
        );
      }
      svg.append(group);
    }
  }

  if (options.note !== undefined) {
    svg.append(
      svgEl(
        "text",
        {
          x: 4,
          y: height - 6,
          fill: theme.faint,
          "font-family": theme.mono,
          "font-size": 9,
        },
        [options.note],
      ),
    );
  }
}

/* -------------------------------------------------------------------------- */
/* Probe descriptions                                                          */
/* -------------------------------------------------------------------------- */

function rate(percent: number): string {
  return `${fmt(percent * 100, 3)}%`;
}

/**
 * One sentence for the last operation, built from the recorded before/after values. `mode` decides
 * whether the values read as bits or as counters, and `sliceBits` adds the slice number for the
 * partitioned layout.
 */
function describeOp(
  op: FilterOp | undefined,
  mode: "bit" | "count",
  sliceBits?: number,
): { summary: string; tone: "hot" | "bad" | "good" | "dim" } {
  if (op === undefined) {
    return { summary: "No probe yet — run add, has or delete to mark this value's k positions.", tone: "dim" };
  }
  const before = op.before ?? [];
  const after = op.after ?? [];
  const hitCount = after.filter((value) => value > 0).length;
  const k = op.probes.length;
  switch (op.op) {
    case "add": {
      const alreadySet = after.filter((value, index) => value > 0 && (before[index] ?? 0) > 0).length;
      const verb = mode === "count" ? "incremented" : "set";
      const was = mode === "count" ? "were already above zero" : "were already set by other values";
      return {
        summary:
          k === 0
            ? `add("${op.value}") ran, but the probe positions could not be read.`
            : `add("${op.value}") ${verb} ${k} ${mode === "count" ? "counter(s)" : "bit(s)"}; ${alreadySet} ${was}.`,
        tone: alreadySet > 0 ? "hot" : "good",
      };
    }
    case "has": {
      if (op.result === true) {
        return {
          summary:
            k === 0
              ? `has("${op.value}") → true.`
              : `has("${op.value}") → true: all ${k}/${k} positions are ${mode === "count" ? "non-zero" : "set"}, so the value MAY be a member — this is also exactly what a false positive looks like.`,
          tone: "hot",
        };
      }
      const clear = Math.max(0, k - hitCount);
      const firstClear = op.probes.find((_position, index) => (after[index] ?? 0) === 0);
      const where = firstClear === undefined ? "" : ` position ${firstClear}${sliceBits === undefined ? "" : ` (slice ${Math.floor(firstClear / sliceBits)})`}`;
      return {
        summary:
          k === 0
            ? `has("${op.value}") → false.`
            : `has("${op.value}") → false: ${clear} of ${k} positions are clear, e.g.${where}. One clear position proves absence — a Bloom filter never has false negatives.`,
        tone: "bad",
      };
    }
    case "delete": {
      const changed = after.filter((value, index) => value !== (before[index] ?? 0)).length;
      const pairs = op.probes
        .map((position, index) => `${position}: ${before[index] ?? 0}→${after[index] ?? 0}`)
        .join(", ");
      return {
        summary:
          k === 0
            ? `delete("${op.value}") → ${String(op.result)}.`
            : `delete("${op.value}") → ${String(op.result)}: decremented ${changed} of ${k} counter(s). ${pairs}. Counters shared with other values can keep their bits "set", which is why deleting a value that was never added can corrupt the filter.`,
        tone: op.result === true ? "good" : "bad",
      };
    }
    case "clear":
      return { summary: "clear() zeroed the whole array; every membership probe now returns false.", tone: "dim" };
    default:
      return { summary: `${op.op} ran; the marked positions are from the last probe of "${op.value ?? ""}".`, tone: "dim" };
  }
}

function probeRows(
  op: FilterOp | undefined,
  mode: "bit" | "count",
  sliceBits?: number,
): (string | number)[][] {
  if (op === undefined || op.probes.length === 0) {
    const columns = sliceBits === undefined ? 5 : 6;
    return [Array.from({ length: columns }, () => "—")];
  }
  return op.probes.map((position, index) => {
    const before = op.before?.[index] ?? 0;
    const after = op.after?.[index] ?? 0;
    const row: (string | number)[] = [`h${index}`, position];
    if (sliceBits !== undefined) row.push(Math.floor(position / sliceBits));
    row.push(
      before,
      after,
      mode === "count" ? (after > 0 ? "set (>0)" : "clear (0)") : after > 0 ? "set" : "clear",
    );
    return row;
  });
}

/* -------------------------------------------------------------------------- */
/* Shared method lists                                                         */
/* -------------------------------------------------------------------------- */

interface BloomCore {
  readonly size: number;
  readonly falsePositiveRate: number;
  readonly bits: number;
  readonly hashes: number;
  add(value: string): void;
  has(value: string): boolean;
  clear(): void;
  validate(): true | string;
  serialize(): string;
}

interface CountCore extends BloomCore {
  delete(value: string): boolean;
}

function bloomMethods<I extends BloomCore>(
  io: FilterIO<I>,
  options: { notes?: Partial<Record<string, string>> } = {},
): readonly MethodDescriptor<I>[] {
  const notes = options.notes ?? {};
  return [
    {
      name: "add",
      signature: "add(value: string): void",
      doc: "Set the k positions of value and increment the insert counter, whether or not value was already present.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const before = capture(io, filter, value);
        filter.add(value);
        const after = capture(io, filter, value);
        recordOp(filter, {
          op: "add",
          value,
          probes: after.probes,
          before: before.values,
          after: after.values,
        });
      },
      resultKind: "void",
      mutates: true,
      note:
        notes.add ??
        "Nothing is returned: a Bloom filter cannot tell you whether the value was already there. size counts add() calls, not distinct values.",
    },
    {
      name: "has",
      signature: "has(value: string): boolean",
      doc: "Test the k positions of value; false as soon as one is clear.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const before = capture(io, filter, value);
        const result = filter.has(value);
        const after = capture(io, filter, value);
        recordOp(filter, {
          op: "has",
          value,
          probes: after.probes,
          before: before.values,
          after: after.values,
          result,
        });
        return result;
      },
      resultKind: "boolean",
      note: notes.has ?? "True means “maybe”: every position is set, which a false positive also satisfies.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Allocate a fresh zeroed array: every membership test returns false afterwards.",
      invoke: (filter) => {
        filter.clear();
        recordOp(filter, { op: "clear", probes: [] });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the configuration and the padding bits of the last word (it does not scan the array).",
      invoke: (filter) => filter.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record with every word; the static deserialize() reads it back.",
      invoke: (filter) => filter.serialize(),
      resultKind: "string",
      note: "Output size tracks the bit count, not the number of inserts.",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of add() calls, not the number of distinct values inserted.",
      invoke: (filter) => filter.size,
      resultKind: "number",
    },
    {
      name: "falsePositiveRate",
      signature: "get falsePositiveRate(): number",
      doc: "Estimated false-positive probability (1 - e^(-k·size/m))^k from the insert counter.",
      invoke: (filter) => filter.falsePositiveRate,
      resultKind: "number",
      note: "An estimate for the configured fill, not a proof and not measured against real queries.",
    },
    {
      name: "bits",
      signature: "get bits(): number",
      doc: "Length m of the bit array as constructed (partitioned filters may round it down).",
      invoke: (filter) => filter.bits,
      resultKind: "number",
    },
    {
      name: "hashes",
      signature: "get hashes(): number",
      doc: "Probe count k: how many positions add() writes and has() checks.",
      invoke: (filter) => filter.hashes,
      resultKind: "number",
    },
  ];
}

function countingMethods(): readonly MethodDescriptor<CountingBloomFilter>[] {
  const base = bloomMethods<CountingBloomFilter>(counterIO, {
    notes: {
      add: "Increments k counters (saturating at 2^32-1) and then the insert counter; the return value is still void.",
      has: "True when all k counters are above zero — a false positive is still possible.",
    },
  });
  const remove: MethodDescriptor<CountingBloomFilter> = {
    name: "delete",
    signature: "delete(value: string): boolean",
    doc: "Decrement every non-zero counter among the k positions; true when at least one changed.",
    params: [filterValueParam],
    invoke: (filter, args) => {
      const value = arg<string>(args, 0, "value");
      const before = capture(counterIO, filter, value);
      const result = filter.delete(value);
      const after = capture(counterIO, filter, value);
      recordOp(filter, {
        op: "delete",
        value,
        probes: after.probes,
        before: before.values,
        after: after.values,
        result,
      });
      return result;
    },
    resultKind: "boolean",
    mutates: true,
    note:
      "Deleting a value that was never added decrements counters other members rely on and can create false negatives — the one failure mode a plain Bloom filter cannot have.",
  };
  // insert delete before clear, matching the class's own API order.
  const index = base.findIndex((method) => method.name === "clear");
  return [...base.slice(0, index), remove, ...base.slice(index)];
}

/* -------------------------------------------------------------------------- */
/* BloomFilter                                                                 */
/* -------------------------------------------------------------------------- */

export const bloomFilter = defineStructure<BloomFilter>({
  meta: {
    id: "bloom-filter",
    name: "BloomFilter",
    module: "sets",
    phase: 2,
    family: "Probabilistic membership (bit array)",
    summary:
      "Approximate membership in a fixed array of m bits: add() sets k hashed positions, has() checks them, and a clear position proves the value was never inserted.",
    useCases:
      "A Bloom filter answers “have I seen this?” in a fixed number of bits, so a cache or CDN can hold the keys of a hundred million URLs in a few hundred megabytes and reject a miss without touching disk or making a network call. Databases use the same trick to skip SSTable reads: an LSM-tree store along the lines of RocksDB keeps a filter per table file, and a point lookup that fails the filter never opens the file. Spam and malicious-URL screening, weak-password checks against a breach corpus, and crawler “already visited” sets all have the same shape — a cheap in-memory gate in front of an expensive exact store. Against HashSet it gives up exactness, deletion and enumeration to buy roughly an order of magnitude less memory per key, with no rehashing and no resizing. The asymmetry is what makes it safe: a false positive only costs one unnecessary exact check, while a false negative would silently lose data, so add() never evicts anything and the filter is only cleared or rebuilt. Size it from the expected insert count and accept that falsePositiveRate is an estimate for the configured fill, not a guarantee.",
    complexity: [
      { operation: "add / has", bound: "O(k)", note: "plus one pass over the string to hash it; independent of m and n" },
      { operation: "space", bound: "O(m) bits", note: "about 1.44·log2(1/p) bits per element at the optimal k" },
      { operation: "falsePositiveRate", bound: "O(1)", note: "computed from the insert counter, not from the bits" },
      { operation: "clear", bound: "O(m / 32)", note: "allocates a fresh zeroed word array" },
      { operation: "serialize", bound: "O(m / 32)", note: "emits every word, so output tracks m not n" },
      { operation: "delete", bound: "not supported", note: "a Bloom filter can only be cleared wholesale" },
    ],
    caveats: [
      "No false negatives, ever: a clear position is proof of absence. False positives happen at roughly falsePositiveRate.",
      "There is no delete(): clearing a bit would create false negatives for every other value that shares it. Use CountingBloomFilter when removals are required.",
      "The bit array is fixed at construction; there is no resize, and an overfilled filter degrades silently (the estimate climbs, nothing throws).",
      "size counts add() calls including re-adds of the same string, so falsePositiveRate is pessimistic when inserts repeat.",
      "falsePositiveRate is the textbook (1 - e^(-kn/m))^k estimate for the configured fill, not a measurement.",
    ],
    tags: ["set", "filter", "probabilistic", "bloom", "approximate membership", "bits"],
    state: "plain",
  },

  factory: {
    create: (ctx) => {
      const filter = new BloomFilter({ bits: BLOOM_BITS, hashes: BLOOM_HASHES, seed: ctx.seed });
      for (const value of SEED_VALUES) filter.add(value);
      return filter;
    },
    initialState:
      "64 bits, k = 3 hashes, seeded with cat, dog, fox, owl and yak (5 inserts). Run has(\"cat\") to mark its three positions, then probe a value you never added — every position may still be set by others, which is a false positive.",
  },

  methods: bloomMethods<BloomFilter>(bitIO),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: string | object): BloomFilter",
      doc: "Rebuild the filter from the bits, hashes, seed, insert count and words recorded by serialize().",
      params: [serializedParam],
      invoke: (args) => BloomFilter.deserialize(arg<string>(args, 0, "json")),
      returnsInstance: true,
      formatResult: (value) => {
        const filter = value as BloomFilter;
        return `BloomFilter  ${filter.bits} bits · k=${filter.hashes} · ${filter.size} insert(s) · falsePositiveRate≈${fmt(filter.falsePositiveRate * 100, 3)}%\n\nRebuilt from the record; “Use as live instance” to inspect its bit array.`;
      },
    },
  ],

  visualizer: {
    view: "Bit array + k probes",
    note: "The strip is the real Uint32Array decoded from serialize(); the k amber/red cells are the positions the filter itself computes for the last value (read-only). When bits > 128 only a window is drawn and the caption says which one — the rest is real, just not shown.",
    render(host, filter) {
      const words = readWords(filter);
      const op = lastOp(filter);
      const total = filter.bits;
      const window = bitWindow(words, total, STRIP_CAP);
      const probes = op?.probes ?? [];
      const setBits = setBitCount(words);
      const occupancy = total === 0 ? 0 : setBits / total;
      const story = describeOp(op, "bit");
      const note =
        window.shown < total
          ? `showing bits ${window.start}–${window.start + window.shown - 1} of ${total} (${total - window.shown} not drawn)`
          : undefined;

      compose(host, [
        {
          title: `${total} bits · k = ${filter.hashes} · ${setBits} set (${rate(occupancy)}) · ${op === undefined ? "no probe yet" : `last ${op.op}(${op.value ?? ""})`}`,
          render: (parent) => {
            renderStrip(parent, {
              segments: [{ start: window.start, count: window.shown }],
              valueAt: (index) => (bitAt(words, index) ? 1 : 0),
              probes,
              probeLabel: op === undefined ? "probe" : `${op.op}("${op.value ?? ""}")`,
              note,
            });
            const chips: { text: string; tone: "hot" | "bad" | "good" | "dim" }[] = [];
            if (op !== undefined && probes.length > 0) {
              const after = op.after ?? [];
              probes.forEach((position, index) => {
                const hit = (after[index] ?? 0) > 0;
                chips.push({ text: `h${index} → bit ${position} ${hit ? "set" : "clear"}`, tone: hit ? "good" : "bad" });
              });
            }
            chips.push({ text: story.summary, tone: story.tone });
            parent.append(chipRow(chips));
            parent.append(
              statTiles([
                { label: "bits (m)", value: String(total) },
                { label: "hashes (k)", value: String(filter.hashes) },
                { label: "set bits", value: `${setBits} / ${total}`, hint: "popcount over the real words" },
                { label: "occupancy", value: rate(occupancy), hint: "set bits / m" },
                {
                  label: "false-positive rate",
                  value: rate(filter.falsePositiveRate),
                  hint: "estimate from the insert counter, not a proof",
                },
                { label: "inserts", value: String(filter.size), hint: "add() calls, including re-adds" },
              ]),
            );
          },
        },
        gridBlock(
          "the k probe positions",
          probeRows(op, "bit"),
          ["hash", "bit position", "before", "after", "state"],
          {
            caption:
              "Double hashing: position i is (h1 + i·h2) mod m, so k probes cost one string hash plus k integer steps. “before” is the bit prior to the last operation, “after” is what it is now.",
          },
        ),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (filter) => {
    const words = readWords(filter);
    const total = filter.bits;
    const setBits = setBitCount(words);
    const op = lastOp(filter);
    return [
      { label: "bits (m)", value: String(total) },
      { label: "hashes (k)", value: String(filter.hashes) },
      { label: "seed", value: String(filter.seed), hint: "perturbs both base hashes" },
      { label: "set bits", value: String(setBits) },
      { label: "occupancy", value: rate(total === 0 ? 0 : setBits / total) },
      { label: "inserts", value: String(filter.size), hint: "add() calls, not distinct values" },
      {
        label: "false-positive rate",
        value: rate(filter.falsePositiveRate),
        hint: "configured estimate for this fill; not a proof",
      },
      { label: "last op", value: op === undefined ? "—" : `${op.op}(${op.value ?? ""})` },
    ];
  },
});

/* -------------------------------------------------------------------------- */
/* PartitionedBloomFilter                                                      */
/* -------------------------------------------------------------------------- */

export const partitionedBloomFilter = defineStructure<PartitionedBloomFilter>({
  meta: {
    id: "partitioned-bloom-filter",
    name: "PartitionedBloomFilter",
    module: "sets",
    phase: 2,
    family: "Probabilistic membership (sliced bits)",
    summary:
      "Bloom filter whose m bits are split into k disjoint slices: hash i writes and tests exactly one bit inside slice i, so a value's probes can never collide with each other.",
    useCases:
      "The partitioned layout splits the bit array into k equal slices, one per hash function, so the k probes of a single value cannot land on the same bit and the array fills evenly even when the input is skewed or adversarial. That predictability is why partitioned filters appear in hardware implementations and in services that pin each slice to its own cache line or memory page: a lookup touches exactly k independent regions, and a hot slice cannot corrupt the rest. The workloads are the familiar approximate-membership ones — CDN and cache admission, per-SSTable database filters, malicious-URL screening, weak-password corpora — where the exact HashSet would be too large. The cost against a classic Bloom filter of the same total size is a slightly higher false-positive rate, because each probe sees a slice of m/k bits rather than the whole array. Like every Bloom filter it never deletes and never grows, so reach for CountingBloomFilter when entries expire and ScalableBloomFilter when the cardinality is unknown. It is not a Container: membership probes only, with the bit slices exposed through serialize() and this visualization.",
    complexity: [
      { operation: "add / has", bound: "O(k)", note: "one probe inside each of the k slices of m/k bits" },
      { operation: "space", bound: "O(m) bits", note: "bits is rounded down to a multiple of k at construction" },
      { operation: "false-positive rate", bound: "≈ (1 - e^(-kn/m))^k", note: "the classic formula, slightly optimistic for a partitioned layout" },
      { operation: "clear / serialize", bound: "O(m / 32)", note: "the slices are one contiguous word array" },
      { operation: "delete", bound: "not supported", note: "same limitation as any plain Bloom filter" },
    ],
    caveats: [
      "The requested `bits` is rounded DOWN to a multiple of `hashes`; the `bits` getter reports the rounded total, which is what the slices actually use.",
      "The inherited falsePositiveRate reuses the classic formula, so treat it as an approximation for a partitioned layout.",
      "No delete and no growth: fixed slices, fixed capacity, cleared only wholesale.",
      "A false positive is still possible when all k slices happen to report a hit; false negatives remain impossible.",
    ],
    tags: ["set", "filter", "probabilistic", "bloom", "partitioned", "slices"],
    state: "plain",
  },

  factory: {
    create: (ctx) => {
      const filter = new PartitionedBloomFilter({
        bits: PARTITION_BITS,
        hashes: BLOOM_HASHES,
        seed: ctx.seed,
      });
      for (const value of SEED_VALUES) filter.add(value);
      return filter;
    },
    initialState:
      "96 bits split into 3 slices of 32, k = 3, seeded with cat, dog, fox, owl and yak. Every value puts exactly one bit in each slice — probe one and watch h0/h1/h2 land in three different bands.",
  },

  methods: bloomMethods<PartitionedBloomFilter>({
    positions: (filter, value) => probePositions(filter, value),
    reader: (filter) => {
      const words = readWords(filter);
      return (index) => (bitAt(words, index) ? 1 : 0);
    },
  }),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: string | object): PartitionedBloomFilter",
      doc: "Rebuild the filter from the bits, hashes, seed, insert count and words recorded by serialize().",
      params: [serializedParam],
      invoke: (args) => PartitionedBloomFilter.deserialize(arg<string>(args, 0, "json")),
      returnsInstance: true,
      formatResult: (value) => {
        const filter = value as PartitionedBloomFilter;
        const slices = Math.max(1, filter.hashes);
        return `PartitionedBloomFilter  ${filter.bits} bits = ${slices} × ${Math.floor(filter.bits / slices)} · k=${filter.hashes} · ${filter.size} insert(s)\n\nRebuilt from the record; “Use as live instance” to inspect the slices.`;
      },
    },
  ],

  visualizer: {
    view: "Slices + k probes",
    note: "One band per slice, decoded from the real word array in serialize(). Hash i can only touch bits inside slice i, which is why the three probes of one value always sit in three different bands. Each slice is capped and labelled with the exact bit range drawn.",
    render(host, filter) {
      const words = readWords(filter);
      const op = lastOp(filter);
      const total = filter.bits;
      const hashes = Math.max(1, filter.hashes);
      const sliceBits = Math.max(1, Math.floor(total / hashes));
      const probes = op?.probes ?? [];
      const setBits = setBitCount(words);
      const story = describeOp(op, "bit", sliceBits);

      // Cap per slice so the stack of bands stays readable: up to 32 bits each.
      const perSlice = Math.min(sliceBits, 32);
      const segments = Array.from({ length: hashes }, (_, slice) => ({
        label: `slice ${slice} · h${slice} · bits ${slice * sliceBits}–${slice * sliceBits + perSlice - 1}${perSlice < sliceBits ? ` of ${sliceBits}` : ""}`,
        start: slice * sliceBits,
        count: perSlice,
      }));
      const hiddenPerSlice = sliceBits - perSlice;

      compose(host, [
        {
          title: `${total} bits = ${hashes} slices × ${sliceBits} · ${setBits} set (${rate(total === 0 ? 0 : setBits / total)}) · ${op === undefined ? "no probe yet" : `last ${op.op}(${op.value ?? ""})`}`,
          render: (parent) => {
            renderStrip(parent, {
              segments,
              valueAt: (index) => (bitAt(words, index) ? 1 : 0),
              probes,
              probeLabel: op === undefined ? "probe" : `${op.op}("${op.value ?? ""}")`,
              note:
                hiddenPerSlice > 0
                  ? `first ${perSlice} of ${sliceBits} bits drawn in each slice — ${hiddenPerSlice * hashes} of ${total} bits are real storage, just not drawn`
                  : undefined,
            });
            const chips: { text: string; tone: "hot" | "bad" | "good" | "dim" }[] = [];
            probes.forEach((position, index) => {
              const hit = (op?.after?.[index] ?? 0) > 0;
              chips.push({
                text: `h${index} → bit ${position} · slice ${Math.floor(position / sliceBits)} · ${hit ? "set" : "clear"}`,
                tone: hit ? "good" : "bad",
              });
            });
            chips.push({ text: story.summary, tone: story.tone });
            parent.append(chipRow(chips));
            parent.append(
              statTiles([
                { label: "bits (m)", value: String(total), hint: "rounded down to a multiple of k" },
                { label: "hashes (k)", value: String(hashes) },
                { label: "slice width", value: String(sliceBits), hint: "m / k bits per hash function" },
                { label: "set bits", value: `${setBits} / ${total}` },
                { label: "occupancy", value: rate(total === 0 ? 0 : setBits / total) },
                { label: "false-positive rate", value: rate(filter.falsePositiveRate), hint: "classic estimate; approximate for a partitioned layout" },
              ]),
            );
          },
        },
        gridBlock(
          "slice occupancy",
          Array.from({ length: hashes }, (_, slice) => {
            const start = slice * sliceBits;
            let set = 0;
            for (let index = start; index < start + sliceBits; index += 1) {
              if (bitAt(words, index)) set += 1;
            }
            return [
              `h${slice}`,
              `${start}–${start + sliceBits - 1}`,
              set,
              rate(sliceBits === 0 ? 0 : set / sliceBits),
              probes.some((position) => Math.floor(position / sliceBits) === slice) ? "probed" : "—",
            ];
          }),
          ["hash", "bit range", "set bits", "occupancy", "last probe"],
          {
            caption:
              "Each slice is its own small filter; the value's k probes are spread one per slice, so they can never collide with each other.",
          },
        ),
        gridBlock(
          "the k probe positions",
          probeRows(op, "bit", sliceBits),
          ["hash", "bit position", "slice", "before", "after", "state"],
          { caption: "h_i always lands in slice i: position = i·sliceBits + ((h1 + i·h2) mod sliceBits)." },
        ),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (filter) => {
    const words = readWords(filter);
    const total = filter.bits;
    const sliceBits = Math.max(1, Math.floor(total / Math.max(1, filter.hashes)));
    const setBits = setBitCount(words);
    const op = lastOp(filter);
    return [
      { label: "bits (m)", value: String(total) },
      { label: "hashes (k)", value: String(filter.hashes) },
      { label: "slice width", value: String(sliceBits) },
      { label: "seed", value: String(filter.seed) },
      { label: "set bits", value: String(setBits) },
      { label: "occupancy", value: rate(total === 0 ? 0 : setBits / total) },
      { label: "inserts", value: String(filter.size) },
      { label: "false-positive rate", value: rate(filter.falsePositiveRate), hint: "classic estimate; approximate here" },
      { label: "last op", value: op === undefined ? "—" : `${op.op}(${op.value ?? ""})` },
    ];
  },
});

/* -------------------------------------------------------------------------- */
/* CountingBloomFilter                                                         */
/* -------------------------------------------------------------------------- */

export const countingBloomFilter = defineStructure<CountingBloomFilter>({
  meta: {
    id: "counting-bloom-filter",
    name: "CountingBloomFilter",
    module: "sets",
    phase: 2,
    family: "Probabilistic membership (counters)",
    summary:
      "Bloom filter with a 32-bit counter per position instead of one bit: add() increments k counters and delete() decrements them, which makes membership removable at roughly 32× the memory.",
    useCases:
      "Replacing each bit with a counter is the standard way to make Bloom membership revocable, and that is what caches and deduplication pipelines need when entries expire: an admission filter for an LRU cache, a per-window “seen this event” set in stream processing, or a dedup gate that must forget old ids. Accounting-style pipelines use it the same way — a counter filter can answer “is this transaction id already in flight?” and release the id when the work finishes, where a plain Bloom filter could only be cleared wholesale. The price is memory: 32 bits per position here is about 32× the bits of an equally wide BloomFilter, and even the common 4-bit-counter compromise costs roughly 4×, while the false-positive rate stays about the same. Deletion is sharp-edged: deleting a value that was never inserted decrements counters other members rely on and can create the false negatives a plain Bloom filter can never have, which is why accounting and dedup workloads delete only values they are certain they inserted. If nothing ever expires use BloomFilter, and if the cardinality is unknown use ScalableBloomFilter. It is not a Container: counters are internal state exposed through serialize() and this drawing, not through toArray().",
    complexity: [
      { operation: "add / has / delete", bound: "O(k)", note: "increments, tests or decrements k counters" },
      { operation: "space", bound: "32 bits per position", note: "≈32× a BloomFilter of the same width; 4-bit counters ≈4×" },
      { operation: "falsePositiveRate", bound: "O(1)", note: "same (1 - e^(-kn/m))^k estimate as BloomFilter" },
      { operation: "clear / serialize", bound: "O(m)", note: "one 32-bit counter per position" },
      { operation: "delete (any value)", bound: "O(k)", note: "correct only for values actually inserted; deleting a stranger decrements counters other members rely on" },
    ],
    caveats: [
      "Counters cost 32 bits each here: the same m as a BloomFilter is about 32× the memory, and a delete-capable filter is never free.",
      "Deleting a value that was never added decrements counters other members rely on; that can introduce false negatives, the one thing a plain Bloom filter cannot do.",
      "Counters saturate at 2^32-1 instead of wrapping, so overflow cannot corrupt neighbours, but a saturated counter would undercount later deletes (unreachable in practice).",
      "Still a fixed-size filter with no resize: too many distinct inserts and the false-positive rate climbs like any Bloom filter.",
      "size is adds minus successful deletes, floored at 0; it does not know how many distinct values are inside.",
    ],
    tags: ["set", "filter", "probabilistic", "bloom", "counting", "deletable"],
    state: "plain",
  },

  factory: {
    create: (ctx) => {
      const filter = new CountingBloomFilter({
        bits: COUNTING_BITS,
        hashes: BLOOM_HASHES,
        seed: ctx.seed,
      });
      for (const value of SEED_VALUES) filter.add(value);
      return filter;
    },
    initialState:
      "64 counters (32 bits each — 256 bytes, versus 8 bytes for the same 64-bit Bloom filter), k = 3, seeded with cat, dog, fox, owl and yak. Cells show counts, not bits: add raises them and delete lowers them. Showing counters is exactly how the memory trade-off becomes visible.",
  },

  methods: countingMethods(),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: string | object): CountingBloomFilter",
      doc: "Rebuild the filter from the bits, hashes, seed, insert count and counters recorded by serialize().",
      params: [serializedParam],
      invoke: (args) => CountingBloomFilter.deserialize(arg<string>(args, 0, "json")),
      returnsInstance: true,
      formatResult: (value) => {
        const filter = value as CountingBloomFilter;
        return `CountingBloomFilter  ${filter.bits} counters · k=${filter.hashes} · ${filter.size} insert(s) − deletes · ${filter.bits * 4} bytes\n\nRebuilt from the record; “Use as live instance” to inspect the counters.`;
      },
    },
  ],

  visualizer: {
    view: "Counters + k probes",
    note: "Each cell is a real 32-bit counter from serialize(), so delete() is visible as numbers dropping and add() as numbers rising. The k marked cells are the counters the last value touches; before → after is reported per probe.",
    render(host, filter) {
      const counters = readCounters(filter);
      const total = filter.bits;
      const op = lastOp(filter);
      const window = counterWindow(counters, STRIP_CAP);
      const probes = op?.probes ?? [];
      const occupied = counters.filter((counter) => counter > 0).length;
      const peak = counters.reduce((max, counter) => Math.max(max, counter), 0);
      const story = describeOp(op, "count");
      const note =
        window.shown < total
          ? `showing counters ${window.start}–${window.start + window.shown - 1} of ${total}`
          : undefined;

      compose(host, [
        {
          title: `${total} counters × 32 bits = ${total * 4} bytes · k = ${filter.hashes} · ${occupied} non-zero · peak ${peak} · ${op === undefined ? "no probe yet" : `last ${op.op}(${op.value ?? ""})`}`,
          render: (parent) => {
            renderStrip(parent, {
              segments: [{ start: window.start, count: window.shown }],
              valueAt: (index) => counters[index] ?? 0,
              probes,
              probeLabel: op === undefined ? "probe" : `${op.op}("${op.value ?? ""}")`,
              countMode: true,
              note,
            });
            const chips: { text: string; tone: "hot" | "bad" | "good" | "dim" }[] = [];
            if (op !== undefined && probes.length > 0) {
              probes.forEach((position, index) => {
                const before = op.before?.[index] ?? 0;
                const after = op.after?.[index] ?? 0;
                chips.push({
                  text: `h${index} → counter ${position}: ${before}→${after}`,
                  tone: after > 0 ? "good" : "bad",
                });
              });
            }
            chips.push({ text: story.summary, tone: story.tone });
            parent.append(chipRow(chips));
            parent.append(
              statTiles([
                { label: "counters (m)", value: String(total) },
                { label: "hashes (k)", value: String(filter.hashes) },
                { label: "non-zero", value: `${occupied} / ${total}`, hint: "positions any value currently claims" },
                { label: "peak count", value: String(peak), hint: "a value above 1 means positions are shared" },
                { label: "memory", value: `${total * 4} bytes`, hint: "32× the bits of an equal-width BloomFilter" },
                { label: "false-positive rate", value: rate(filter.falsePositiveRate), hint: "estimate from the insert counter" },
                { label: "inserts − deletes", value: String(filter.size), hint: "floored at 0; not a distinct count" },
              ]),
            );
          },
        },
        gridBlock(
          "the k counters this value touches",
          probeRows(op, "count"),
          ["hash", "counter", "before", "after", "state"],
          {
            caption:
              "delete() decrements only the counters above zero among these k. A counter shared with another value cannot be dropped to zero without making that other value a false negative.",
          },
        ),
        {
          title: "why a counting filter is the deletable one",
          render: (parent) => {
            parent.append(
              htmlEl("p", {
                className: "viz-caption",
                text: "Bits cannot be un-set: the same bit may be standing in for a dozen other values. A counter records HOW MANY values claim the position, so one remover can give its claim back without erasing the others — and re-adding the same value puts those claims back, which is the undo. That is the whole trade: 32× the memory (or ~4× with 4-bit counters) for revocable membership.",
              }),
            );
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (filter) => {
    const counters = readCounters(filter);
    const total = filter.bits;
    const occupied = counters.filter((counter) => counter > 0).length;
    const peak = counters.reduce((max, counter) => Math.max(max, counter), 0);
    const op = lastOp(filter);
    return [
      { label: "counters (m)", value: String(total) },
      { label: "hashes (k)", value: String(filter.hashes) },
      { label: "seed", value: String(filter.seed) },
      { label: "non-zero counters", value: `${occupied} / ${total}` },
      { label: "peak count", value: String(peak) },
      { label: "memory", value: `${total * 4} bytes`, hint: "32 bits per counter" },
      { label: "inserts − deletes", value: String(filter.size) },
      { label: "false-positive rate", value: rate(filter.falsePositiveRate), hint: "configured estimate for this fill" },
      { label: "last op", value: op === undefined ? "—" : `${op.op}(${op.value ?? ""})` },
    ];
  },
});

/* -------------------------------------------------------------------------- */
/* ScalableBloomFilter                                                         */
/* -------------------------------------------------------------------------- */

interface StageView {
  index: number;
  bits: number;
  hashes: number;
  size: number;
  capacity: number;
  words: number[];
}

/**
 * The stage list, read from serialize(). The filters nested there are plain records (no methods),
 * which is all the drawing needs; per-stage probes come from the live stage instances below.
 */
function readStages(filter: Serialized): StageView[] {
  const record = readRecord(filter);
  const rawFilters = Array.isArray(record.filters) ? record.filters : [];
  const capacities = Array.isArray(record.capacities) ? record.capacities : [];
  return rawFilters.map((raw, index) => {
    const item = raw !== null && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
    return {
      index,
      bits: toInt(item.bits),
      hashes: toInt(item.hashes),
      size: toInt(item.size),
      capacity: toInt(capacities[index]),
      words: wordArray(item.words),
    };
  });
}

/** The live stage instances, needed only to ask each stage for its own probe positions. */
function stageInstances(filter: ScalableBloomFilter): BloomFilter[] {
  const candidate = filter as unknown as { _filters?: unknown };
  if (!Array.isArray(candidate._filters)) return [];
  return candidate._filters.filter(
    (item): item is BloomFilter => typeof (item as { has?: unknown }).has === "function",
  );
}

function stageRate(stage: StageView): number {
  if (stage.size === 0 || stage.bits === 0) return 0;
  return (1 - Math.exp((-stage.hashes * stage.size) / stage.bits)) ** stage.hashes;
}

export const scalableBloomFilter = defineStructure<ScalableBloomFilter>({
  meta: {
    id: "scalable-bloom-filter",
    name: "ScalableBloomFilter",
    module: "sets",
    phase: 2,
    family: "Probabilistic membership (stacked stages)",
    summary:
      "Bloom filter for unknown cardinality: an append-only stack of filters, each with its own capacity and a tighter error target, so the aggregate false-positive rate converges as the input grows.",
    useCases:
      "ScalableBloomFilter is for streams where the number of distinct items is not known in advance: log and event deduplication, unbounded crawl frontiers, per-tenant “have I seen this user” sets that start tiny and grow, and long-running caches whose key space keeps drifting. Instead of guessing m up front it appends a new, larger stage whenever the newest one reaches its insert capacity, tightening each stage's error target so the compound false-positive rate converges rather than climbing. That is the trade against a fixed Bloom filter: a miss must probe every stage, O(k log n) instead of O(k), and you get growth without ever rehashing or dropping existing keys. It still never shrinks and never deletes — capacity is append-only, so a filter that peaked during a traffic spike keeps every stage forever, and the only reset is clear(). If removals are required use CountingBloomFilter; if the cardinality really is bounded, one correctly sized BloomFilter is simpler and cheaper per query. As with every Bloom filter, false positives are the cost you accept and false negatives are impossible.",
    complexity: [
      { operation: "add", bound: "O(k) amortized", note: "writes only the newest stage; a growth step allocates O(bits_s / 32)" },
      { operation: "has", bound: "O(k · s) = O(k log n)", note: "s = O(log(n / capacity)) stages; a miss probes them all" },
      { operation: "space", bound: "O(total bits)", note: "each stage is bits·growth/tightening larger than the last" },
      { operation: "stage count", bound: "O(log(n / capacity))", note: "with growthFactor 2, capacity doubles per stage" },
      { operation: "clear", bound: "O(initial bits / 32)", note: "discards every stage and allocates one fresh initial stage" },
      { operation: "delete", bound: "not supported", note: "stages are append-only; growth is one-way" },
    ],
    caveats: [
      "Has no delete() and never shrinks: stages are append-only, so the filter keeps the high-water-mark footprint of its busiest moment until clear().",
      "has() must probe every stage when the answer is false, so misses cost O(k · stages), not O(k).",
      "falsePositiveRate is a configured estimate compounded over stages, not a measurement of your actual keys.",
      "With the defaults (growthFactor 2, tighteningRatio 0.9) each new stage is about 2.2× the bits of the previous one, so total memory jumps in steps.",
      "The requested `bits` and `capacity` size only stage 0; later stages choose their own sizes from the growth policy.",
    ],
    tags: ["set", "filter", "probabilistic", "bloom", "scalable", "unbounded", "stages"],
    state: "plain",
  },

  factory: {
    create: (ctx) => {
      const filter = new ScalableBloomFilter({
        bits: SCALABLE_BITS,
        hashes: BLOOM_HASHES,
        capacity: SCALABLE_CAPACITY,
        seed: ctx.seed,
      });
      for (const value of SEED_VALUES) filter.add(value);
      return filter;
    },
    initialState:
      "Started with 64 bits and capacity 4, then seeded with 5 values — so the stack already grew once: stage 0 (64 bits, 4/4 inserts) and stage 1 (143 bits, 1/8 inserts). Add a value and the newest stage takes it; fill 8 and a third stage appears.",
  },

  methods: [
    {
      name: "add",
      signature: "add(value: string): void",
      doc: "Insert into the newest stage, first appending a larger stage when that one is at capacity.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const beforeCount = filter.filterCount;
        filter.add(value);
        const stages = stageInstances(filter);
        // Read the probes AFTER the insert so a stage created by this very add also gets its
        // markers; positions are a pure function of value + stage config, so nothing is disturbed.
        const stageProbes = stages.map((stage) => probePositions(stage, value));
        const stageHits = stages.map((stage) => stage.has(value));
        recordOp(filter, {
          op: "add",
          value,
          probes: stageProbes[stageProbes.length - 1] ?? [],
          stageProbes,
          stageHits,
          extra:
            stages.length > beforeCount
              ? `stage ${stages.length - 1} created on this insert`
              : `inserted into the newest stage (stage ${stages.length - 1})`,
        });
      },
      resultKind: "void",
      mutates: true,
      note: "The only op that can grow the stack: when the newest stage is full, a larger stage is allocated first and the value goes there.",
    },
    {
      name: "has",
      signature: "has(value: string): boolean",
      doc: "Probe every stage in order; false only after all of them miss.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const stages = stageInstances(filter);
        const stageProbes = stages.map((stage) => probePositions(stage, value));
        const stageHits = stages.map((stage) => stage.has(value));
        const result = filter.has(value);
        recordOp(filter, { op: "has", value, probes: [], stageProbes, stageHits, result });
        return result;
      },
      resultKind: "boolean",
      note: "A true answer stops at the first hit; a false answer costs a probe of every stage, O(k · stages).",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Throw away every stage and start again with one empty initial stage.",
      invoke: (filter) => {
        filter.clear();
        recordOp(filter, { op: "clear", probes: [], stageProbes: [] });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check that every stage is healthy and that capacities line up with stages.",
      invoke: (filter) => filter.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record of the growth policy and every stage's words, nested.",
      invoke: (filter) => filter.serialize(),
      resultKind: "string",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Total insert count across all stages (add() calls, not distinct values).",
      invoke: (filter) => filter.size,
      resultKind: "number",
    },
    {
      name: "bits",
      signature: "get bits(): number",
      doc: "Total bits summed over every stage.",
      invoke: (filter) => filter.bits,
      resultKind: "number",
    },
    {
      name: "hashes",
      signature: "get hashes(): number",
      doc: "Probe count k, the same for every stage.",
      invoke: (filter) => filter.hashes,
      resultKind: "number",
    },
    {
      name: "filterCount",
      signature: "get filterCount(): number",
      doc: "Number of stages currently on the stack.",
      invoke: (filter) => filter.filterCount,
      resultKind: "number",
    },
    {
      name: "growthFactor",
      signature: "get growthFactor(): number",
      doc: "Capacity multiplier used when a new stage is appended.",
      invoke: (filter) => filter.growthFactor,
      resultKind: "number",
    },
    {
      name: "tighteningRatio",
      signature: "get tighteningRatio(): number",
      doc: "Per-stage error tightening: each new stage is growthFactor / tighteningRatio times larger in bits.",
      invoke: (filter) => filter.tighteningRatio,
      resultKind: "number",
    },
    {
      name: "falsePositiveRate",
      signature: "get falsePositiveRate(): number",
      doc: "1 - prod(1 - p_i) over the stages: the chance that at least one stage reports a hit.",
      invoke: (filter) => filter.falsePositiveRate,
      resultKind: "number",
      note: "Compounded estimate over stages that were sized for a target fill, not a proof.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: string | object): ScalableBloomFilter",
      doc: "Rebuild every stage and the growth policy from the record written by serialize().",
      params: [serializedParam],
      invoke: (args) => ScalableBloomFilter.deserialize(arg<string>(args, 0, "json")),
      returnsInstance: true,
      formatResult: (value) => {
        const filter = value as ScalableBloomFilter;
        return `ScalableBloomFilter  ${filter.filterCount} stage(s) · ${filter.bits} bits total · ${filter.size} insert(s) · aggregate rate≈${fmt(filter.falsePositiveRate * 100, 3)}%\n\nRebuilt from the record; “Use as live instance” to inspect the stage stack.`;
      },
    },
  ],

  visualizer: {
    view: "Stage stack",
    note: "One strip per stage, each decoded from the nested words in serialize(). The growth story is the point: stage 0 is small and full, later stages are larger and sparser. Per-stage probe markers come from each live stage's own positions() generator (read-only).",
    render(host, filter) {
      const stages = readStages(filter);
      const op = lastOp(filter);
      const totalBits = stages.reduce((total, stage) => total + stage.bits, 0);
      const totalSet = stages.reduce((total, stage) => total + setBitCount(stage.words), 0);

      if (stages.length === 0) {
        compose(host, [
          {
            title: "no stages",
            render: (parent) => parent.append(htmlEl("div", { className: "viz-empty", text: "the serialized stage list is empty" })),
          },
        ]);
        return;
      }

      const blocks = stages.map((stage) => {
        const probes = op?.stageProbes?.[stage.index] ?? [];
        const window = bitWindow(stage.words, stage.bits, 96);
        const setBits = setBitCount(stage.words);
        const occupancy = stage.bits === 0 ? 0 : setBits / stage.bits;
        const full = stage.capacity > 0 && stage.size >= stage.capacity;
        const hit = op?.stageHits?.[stage.index];
        return {
          title: `stage ${stage.index} · ${stage.bits} bits · k = ${stage.hashes} · ${stage.size}/${stage.capacity} inserts${full ? " · FULL" : ""} · ${setBits} set (${rate(occupancy)}) · p≈${rate(stageRate(stage))}${hit === true ? " · reports a hit" : hit === false ? " · misses" : ""}`,
          render: (parent: HTMLElement) => {
            renderStrip(parent, {
              segments: [{ start: window.start, count: window.shown }],
              valueAt: (index) => (bitAt(stage.words, index) ? 1 : 0),
              probes,
              probeLabel: op === undefined ? "probe" : `${op.op}("${op.value ?? ""}")`,
              note:
                window.shown < stage.bits
                  ? `showing bits ${window.start}–${window.start + window.shown - 1} of ${stage.bits}`
                  : undefined,
            });
            if (probes.length > 0) {
              const chips: { text: string; tone: "hot" | "bad" | "good" | "dim" }[] = [];
              probes.forEach((position, index) => {
                const hitBit = bitAt(stage.words, position);
                chips.push({
                  text: `h${index} → bit ${position} · ${hitBit ? "set" : "clear"}`,
                  tone: hitBit ? "good" : "bad",
                });
              });
              parent.append(chipRow(chips));
            }
          },
        };
      });

      const summary = stages.map((stage) => [
        String(stage.index),
        String(stage.bits),
        String(stage.hashes),
        `${stage.size} / ${stage.capacity}`,
        stage.capacity > 0 && stage.size >= stage.capacity ? "full" : "open",
        String(setBitCount(stage.words)),
        rate(stage.bits === 0 ? 0 : setBitCount(stage.words) / stage.bits),
        rate(stageRate(stage)),
        op?.stageHits?.[stage.index] === undefined
          ? "—"
          : op.stageHits[stage.index]
            ? "hit"
            : "miss",
      ]);

      const story =
        op === undefined
          ? "No probe yet — add or has a value to light up its positions in every stage."
          : op.op === "add"
            ? `add("${op.value}") → ${op.extra ?? "inserted into the newest stage"}; older stages keep their bits untouched.`
            : op.op === "has"
              ? `has("${op.value}") → ${String(op.result)}: ${op.result === true ? `stage ${(op.stageHits ?? []).findIndex((hit) => hit)} reported a hit first` : "every stage missed, so the value is definitely absent"}.`
              : "clear() threw the whole stack away and started a fresh initial stage.";

      compose(host, [
        {
          title: `${stages.length} stage(s) · ${totalBits} bits total · ${totalSet} set · k = ${filter.hashes} · growth ×${filter.growthFactor} / tighten ${filter.tighteningRatio} · aggregate p≈${rate(filter.falsePositiveRate)}`,
          render: (parent) => {
            parent.append(chipRow([{ text: story, tone: op?.op === "has" && op.result === true ? "hot" : "good" }]));
            parent.append(
              statTiles([
                { label: "stages", value: String(filter.filterCount) },
                { label: "total bits", value: String(filter.bits), hint: "summed over every stage" },
                { label: "inserts", value: String(filter.size) },
                { label: "hashes (k)", value: String(filter.hashes) },
                { label: "aggregate rate", value: rate(filter.falsePositiveRate), hint: "1 - prod(1 - p_i)" },
                { label: "growth", value: `×${filter.growthFactor}`, hint: "capacity multiplier per stage" },
                { label: "tightening", value: String(filter.tighteningRatio), hint: "bits multiplier is growth / tightening" },
              ]),
            );
          },
        },
        ...blocks,
        gridBlock(
          "stage table",
          summary,
          ["stage", "bits", "k", "inserts", "state", "set", "occupancy", "p (stage)", "last probe"],
          {
            caption:
              "Each row is one independent Bloom filter. `add` writes only the newest row; `has` must clear every row before it may answer false.",
          },
        ),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (filter) => {
    const stages = readStages(filter);
    const totalBits = stages.reduce((total, stage) => total + stage.bits, 0);
    const totalSet = stages.reduce((total, stage) => total + setBitCount(stage.words), 0);
    const op = lastOp(filter);
    return [
      { label: "stages", value: String(filter.filterCount) },
      { label: "total bits", value: String(totalBits) },
      { label: "set bits", value: String(totalSet) },
      {
        label: "occupancy",
        value: rate(totalBits === 0 ? 0 : totalSet / totalBits),
        hint: "set bits / total bits; later stages are deliberately sparser",
      },
      { label: "inserts", value: String(filter.size) },
      { label: "growth factor", value: String(filter.growthFactor) },
      { label: "tightening ratio", value: String(filter.tighteningRatio) },
      {
        label: "false-positive rate",
        value: rate(filter.falsePositiveRate),
        hint: "compounded over stages; a configured estimate, not a proof",
      },
      { label: "seed", value: String((readRecord(filter).seed as number | undefined) ?? "—") },
      { label: "last op", value: op === undefined ? "—" : `${op.op}(${op.value ?? ""})` },
    ];
  },
});
