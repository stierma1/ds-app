/**
 * CuckooFilter — deletable approximate membership with short fingerprints in two candidate buckets.
 *
 * Not a Container: no toArray(), no iterator, so `meta.state: "plain"` and the State panel shows
 * derived metrics only.
 *
 * The drawing reads the exact bucket/stash layout from `serialize().layout` — the real storage, not
 * a reconstruction. The two candidate buckets of the last key are recomputed by the filter's own
 * `primaryIndex`/`altIndex` helpers, called read-only with a defensive fallback (the same
 * reach-through pattern `sets/common.ts` uses for union-find internals). Fingerprints are all that
 * is stored, so the drawing can never show the original strings — that is the point of the design.
 */
import { CuckooFilter } from "@ds/sets/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { hostWidth, htmlEl, renderEmpty, svgEl, svgRoot, theme } from "../../viz/index.ts";
import { compose, fmt, gridBlock } from "./common.ts";

/** Five short values: a readable load factor with no chance of a full table. */
const SEED_VALUES: readonly string[] = ["cat", "dog", "fox", "owl", "yak"];

const BUCKETS = 16;
const BUCKET_SIZE = 4;
const FINGERPRINT_BITS = 8;
const MAX_KICKS = 500;
/** Buckets drawn in the map; beyond this the caption says what is hidden. */
const MAX_DRAWN_BUCKETS = 24;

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
  placeholder: '{"type":"CuckooFilter","version":1,"buckets":16,...}',
  description:
    "Paste the output of serialize() as raw JSON text (or a JSON object literal); deserialize() accepts either.",
};

/* -------------------------------------------------------------------------- */
/* Reading the layout                                                          */
/* -------------------------------------------------------------------------- */

interface FingerprintEntry {
  fingerprint: number;
  hash: number;
}

interface Layout {
  bucketCount: number;
  bucketSize: number;
  fingerprintBits: number;
  maxKicks: number;
  seed: number;
  size: number;
  buckets: FingerprintEntry[][];
  stash: FingerprintEntry[];
}

function readRecord(instance: { serialize(): string }): Record<string, unknown> {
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

function toEntry(raw: unknown): FingerprintEntry | null {
  if (!Array.isArray(raw) || raw.length < 2) return null;
  const fingerprint = raw[0];
  const hash = raw[1];
  if (typeof fingerprint !== "number" || typeof hash !== "number") return null;
  return { fingerprint, hash };
}

function toEntries(raw: unknown): FingerprintEntry[] {
  if (!Array.isArray(raw)) return [];
  const entries: FingerprintEntry[] = [];
  for (const item of raw) {
    const entry = toEntry(item);
    if (entry !== null) entries.push(entry);
  }
  return entries;
}

/** The exact bucket + stash layout, straight from serialize(). */
function readLayout(filter: CuckooFilter): Layout {
  const record = readRecord(filter);
  const rawLayout =
    record.layout !== null && typeof record.layout === "object"
      ? (record.layout as Record<string, unknown>)
      : {};
  return {
    bucketCount: toInt(record.buckets),
    bucketSize: toInt(record.bucketSize),
    fingerprintBits: toInt(record.fingerprintBits),
    maxKicks: toInt(record.maxKicks),
    seed: toInt(record.seed),
    size: toInt(record.size),
    buckets: Array.isArray(rawLayout.buckets)
      ? rawLayout.buckets.map((bucket) => toEntries(bucket))
      : [],
    stash: toEntries(rawLayout.stash),
  };
}

/* -------------------------------------------------------------------------- */
/* Candidate buckets                                                           */
/* -------------------------------------------------------------------------- */

interface CuckooProbe {
  hash: number;
  fingerprint: number;
  primary: number;
  alternate: number;
}

interface CuckooInternals {
  hashValue?: (value: string) => number;
  fingerprint?: (hash: number) => number;
  primaryIndex?: (hash: number) => number;
  altIndex?: (hash: number, fingerprint: number) => number;
}

/**
 * hash → fingerprint → primary/alternate bucket, computed by the instance's own private helpers
 * (read-only: none of them mutates). Returns null if the shape ever changes, in which case the
 * drawing shows the buckets but no candidate highlight.
 */
function probeOf(filter: CuckooFilter, value: string): CuckooProbe | null {
  const candidate = filter as unknown as CuckooInternals;
  if (
    typeof candidate.hashValue !== "function" ||
    typeof candidate.fingerprint !== "function" ||
    typeof candidate.primaryIndex !== "function" ||
    typeof candidate.altIndex !== "function"
  ) {
    return null;
  }
  try {
    const hash = candidate.hashValue.call(filter, value);
    const fingerprint = candidate.fingerprint.call(filter, hash);
    return {
      hash,
      fingerprint,
      primary: candidate.primaryIndex.call(filter, hash),
      alternate: candidate.altIndex.call(filter, hash, fingerprint),
    };
  } catch {
    return null;
  }
}

function findFingerprint(layout: Layout, probe: CuckooProbe | null): number | null {
  if (probe === null) return null;
  for (const index of [probe.primary, probe.alternate]) {
    if ((layout.buckets[index] ?? []).some((entry) => entry.fingerprint === probe.fingerprint)) {
      return index;
    }
  }
  return null;
}

/* -------------------------------------------------------------------------- */
/* Last-operation record                                                       */
/* -------------------------------------------------------------------------- */

interface CuckooOp {
  op: string;
  value?: string;
  probe?: CuckooProbe | null;
  result?: boolean;
  /** Buckets whose slot contents changed during the call (kicks show up as extra entries). */
  movedBuckets: number[];
  /** Bucket that received or lost the fingerprint, or where has() found it. */
  touched: number | null;
  /** True when the fingerprint was found/placed in the overflow stash instead of a bucket. */
  inStash: boolean;
  stashBefore: number;
  stashAfter: number;
  /** add() only: true when a rejected add left the serialized layout byte-identical. */
  rolledBack?: boolean;
  /** add() only: null when validate() is happy, otherwise its complaint. */
  health?: string | null;
}

const OPS = new WeakMap<object, CuckooOp>();

function recordOp(instance: object, op: CuckooOp): void {
  OPS.set(instance, op);
}

function lastOp(instance: object): CuckooOp | undefined {
  return OPS.get(instance);
}

function bucketSignature(bucket: readonly FingerprintEntry[]): string {
  return bucket.map((entry) => `${entry.fingerprint}:${entry.hash}`).join(",");
}

function changedBuckets(before: Layout, after: Layout): number[] {
  const moved: number[] = [];
  const count = Math.max(before.buckets.length, after.buckets.length);
  for (let index = 0; index < count; index += 1) {
    if (bucketSignature(before.buckets[index] ?? []) !== bucketSignature(after.buckets[index] ?? [])) {
      moved.push(index);
    }
  }
  return moved;
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

function pct(value: number): string {
  return `${fmt(value * 100, 1)}%`;
}

function fpLabel(fingerprint: number): string {
  return `#${fingerprint.toString(16)}`;
}

function stashBound(layout: Layout): number {
  return Math.max(8, Math.floor(layout.bucketCount * layout.bucketSize * 0.02));
}

function estimateFalsePositive(layout: Layout): number {
  const range = 2 ** layout.fingerprintBits - 1;
  if (range <= 0) return 0;
  return (2 * layout.bucketSize) / range;
}

function chip(text: string, tone: "hot" | "bad" | "good" | "dim"): HTMLElement {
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
  return htmlEl("span", {
    text,
    attrs: {
      style: `display:inline-flex;align-items:center;gap:5px;padding:3px 7px;margin:0 6px 6px 0;border-radius:6px;border:1px solid ${color};background:${background};color:${color};font:11px/1.4 ${theme.mono}`,
    },
  });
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
/* Bucket map                                                                  */
/* -------------------------------------------------------------------------- */

interface MapOptions {
  probe: CuckooProbe | null;
  touched: number | null;
  moved: readonly number[];
}

/** A 4-column map of buckets, each drawn as its slots, plus the overflow stash underneath. */
function renderBucketMap(host: HTMLElement, layout: Layout, options: MapOptions): void {
  if (layout.buckets.length === 0) {
    renderEmpty(host, "no buckets in the serialized layout");
    return;
  }
  const width = Math.max(440, Math.min(hostWidth(host), 920));
  const slotW = 24;
  const slotH = 20;
  const slotGap = 3;
  const pad = 5;
  const labelH = 15;
  const gapX = 16;
  const gapY = 18;
  const startX = 14;
  const boxW = layout.bucketSize * slotW + Math.max(0, layout.bucketSize - 1) * slotGap + pad * 2;
  const boxH = slotH + pad * 2;
  const cols = Math.max(1, Math.min(4, Math.floor((width - startX * 2) / (boxW + gapX))));
  const shown = Math.min(layout.buckets.length, MAX_DRAWN_BUCKETS);
  const rows = Math.max(1, Math.ceil(shown / cols));
  const stashSlots = Math.min(10, Math.max(layout.stash.length, 4));
  const stashTop = 8 + rows * (labelH + boxH + gapY) + 6;
  const height = stashTop + 30 + 26;

  const svg = svgRoot(host, width, height);
  const candidates = new Set<number>(
    options.probe === null
      ? options.touched === null
        ? []
        : [options.touched]
      : [options.probe.primary, options.probe.alternate],
  );
  const moved = new Set(options.moved);

  for (let index = 0; index < shown; index += 1) {
    const column = index % cols;
    const row = Math.floor(index / cols);
    const x = startX + column * (boxW + gapX);
    const y = 8 + row * (labelH + boxH + gapY) + labelH;
    const bucket = layout.buckets[index] ?? [];
    const isCandidate = candidates.has(index);
    const isTouched = options.touched === index;
    const isMoved = moved.has(index);

    // Label above the box: index, fill, and what role this bucket played.
    const role = isTouched
      ? " ◂ touched"
      : isMoved
        ? " ◂ kicked"
        : isCandidate
          ? " ◂ candidate"
          : "";
    svg.append(
      svgEl(
        "text",
        {
          x,
          y: y - 4,
          fill: isTouched ? theme.good : isCandidate || isMoved ? theme.hot : theme.muted,
          "font-family": theme.mono,
          "font-size": 9,
        },
        [`b${index} · ${bucket.length}/${layout.bucketSize}${role}`],
      ),
    );

    if (isMoved && !isTouched) {
      svg.append(
        svgEl("rect", {
          x: x - 2,
          y: y - 2,
          width: boxW + 4,
          height: boxH + 4,
          rx: 8,
          fill: "none",
          stroke: theme.hot,
          "stroke-width": 1,
          "stroke-dasharray": "3 2",
        }),
      );
    }
    svg.append(
      svgEl("rect", {
        x,
        y,
        width: boxW,
        height: boxH,
        rx: 6,
        fill: theme.node,
        stroke: isTouched ? theme.good : isCandidate ? theme.hot : theme.line,
        "stroke-width": isTouched || isCandidate ? 2 : 1.2,
      }),
    );

    for (let slot = 0; slot < layout.bucketSize; slot += 1) {
      const entry = bucket[slot];
      const sx = x + pad + slot * (slotW + slotGap);
      const sy = y + pad;
      svg.append(
        svgEl(
          "rect",
          {
            x: sx,
            y: sy,
            width: slotW,
            height: slotH,
            rx: 3,
            fill: entry === undefined ? theme.grid : theme.accentSoft,
            stroke: entry === undefined ? theme.line : theme.accentLine,
            "stroke-width": 1,
          },
          [
            svgEl(
              "title",
              {},
              [
                entry === undefined
                  ? `bucket ${index}, slot ${slot} · empty`
                  : `bucket ${index}, slot ${slot} · fingerprint ${entry.fingerprint} (${fpLabel(entry.fingerprint)}) · full hash ${entry.hash}`,
              ],
            ),
          ],
        ),
      );
      if (entry !== undefined) {
        svg.append(
          svgEl(
            "text",
            {
              x: sx + slotW / 2,
              y: sy + slotH / 2 + 0.5,
              "text-anchor": "middle",
              "dominant-baseline": "middle",
              fill: theme.text,
              "font-family": theme.mono,
              "font-size": 8.5,
            },
            [fpLabel(entry.fingerprint)],
          ),
        );
      }
    }
  }

  if (shown < layout.buckets.length) {
    svg.append(
      svgEl(
        "text",
        {
          x: startX,
          y: 8 + rows * (labelH + boxH + gapY) - 2,
          fill: theme.faint,
          "font-family": theme.mono,
          "font-size": 9,
        },
        [`${layout.buckets.length - shown} more bucket(s) not drawn (b${shown} … b${layout.buckets.length - 1})`],
      ),
    );
  }

  // Overflow stash: a bounded linear list, not a bucket.
  svg.append(
    svgEl(
      "text",
      {
        x: startX,
        y: stashTop + 10,
        fill: theme.muted,
        "font-family": theme.mono,
        "font-size": 9,
      },
      [`overflow stash · ${layout.stash.length}/${stashBound(layout)} (scanned linearly by has/delete)`],
    ),
  );
  const stashY = stashTop + 18;
  for (let slot = 0; slot < stashSlots; slot += 1) {
    const entry = layout.stash[slot];
    const sx = startX + slot * (slotW + slotGap);
    svg.append(
      svgEl(
        "rect",
        {
          x: sx,
          y: stashY,
          width: slotW,
          height: slotH,
          rx: 3,
          fill: entry === undefined ? theme.grid : theme.hotSoft,
          stroke: entry === undefined ? theme.line : theme.hot,
          "stroke-width": entry === undefined ? 1 : 1.4,
          "stroke-dasharray": entry === undefined ? "2 2" : undefined,
        },
        [svgEl("title", {}, [entry === undefined ? `stash slot ${slot} · empty` : `stash slot ${slot} · fingerprint ${fpLabel(entry.fingerprint)}`])],
      ),
    );
    if (entry !== undefined) {
      svg.append(
        svgEl(
          "text",
          {
            x: sx + slotW / 2,
            y: stashY + slotH / 2 + 0.5,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: theme.hot,
            "font-family": theme.mono,
            "font-size": 8.5,
          },
          [fpLabel(entry.fingerprint)],
        ),
      );
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Last-operation story                                                        */
/* -------------------------------------------------------------------------- */

function describeOp(
  op: CuckooOp | undefined,
  layout: Layout,
): { summary: string; tone: "hot" | "bad" | "good" | "dim" } {
  if (op === undefined) {
    return {
      summary: "No operation yet — run add, has or delete to highlight a key's two candidate buckets.",
      tone: "dim",
    };
  }
  const fp = op.probe === null || op.probe === undefined ? null : fpLabel(op.probe.fingerprint);
  switch (op.op) {
    case "add": {
      if (op.result === false) {
        const after =
          op.rolledBack === true
            ? " The layout is byte-identical to before the call: this is a capacity signal, not an error."
            : " The filter was NOT restored — see the note below.";
        return {
          summary: `add("${op.value}") → false: the kick loop and the ${stashBound(layout)}-slot stash could not place ${fp ?? "the fingerprint"}.${after}`,
          tone: "bad",
        };
      }
      if (op.stashAfter > op.stashBefore) {
        return {
          summary: `add("${op.value}") → true after kicks: the displaced fingerprint overflowed into the stash (${op.stashBefore} → ${op.stashAfter} of ${stashBound(layout)}). Lookups now also scan the stash linearly.`,
          tone: "hot",
        };
      }
      if (op.movedBuckets.length > 1) {
        return {
          summary: `add("${op.value}") → true with kicks: fingerprints were displaced across ${op.movedBuckets.length} buckets (bounded by maxKicks = ${layout.maxKicks}) before ${fp ?? "the new fingerprint"} found a home.`,
          tone: "hot",
        };
      }
      return {
        summary:
          op.touched === null
            ? `add("${op.value}") → true: ${fp ?? "the fingerprint"} was placed.`
            : `add("${op.value}") → true: ${fp ?? "the fingerprint"} placed in bucket ${op.touched} (${(layout.buckets[op.touched] ?? []).length}/${layout.bucketSize} slots used).`,
        tone: "good",
      };
    }
    case "has": {
      if (op.result === true) {
        return {
          summary: `has("${op.value}") → true: fingerprint ${fp ?? "?"} was found ${op.inStash ? "in the overflow stash" : op.touched === null ? "in a candidate bucket" : `in bucket ${op.touched}`}. A different string with the same fingerprint would also answer true — that is the false-positive mode.`,
          tone: "hot",
        };
      }
      return {
        summary: `has("${op.value}") → false: fingerprint ${fp ?? "?"} is in neither bucket ${op.probe?.primary ?? "?"} nor ${op.probe?.alternate ?? "?"}, and not in the stash. Because delete removes a fingerprint rather than decrementing shared counters, a false here is a reliable absence signal.`,
        tone: "bad",
      };
    }
    case "delete": {
      if (op.result === true) {
        return {
          summary: `delete("${op.value}") → true: removed fingerprint ${fp ?? "?"} from ${op.inStash ? "the overflow stash" : op.touched === null ? "a candidate bucket" : `bucket ${op.touched}`}; ${layout.size} entr${layout.size === 1 ? "y" : "ies"} remain.`,
          tone: "good",
        };
      }
      return {
        summary: `delete("${op.value}") → false: fingerprint ${fp ?? "?"} was in neither candidate bucket nor the stash, so nothing was removed.`,
        tone: "bad",
      };
    }
    case "clear":
      return { summary: "clear() reallocated every bucket and dropped the stash; size is 0.", tone: "dim" };
    default:
      return { summary: `${op.op} ran.`, tone: "dim" };
  }
}

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const cuckooFilter = defineStructure<CuckooFilter>({
  meta: {
    id: "cuckoo-filter",
    name: "CuckooFilter",
    module: "sets",
    phase: 2,
    family: "Probabilistic membership (fingerprint buckets)",
    summary:
      "Deletable approximate membership: each value becomes a short fingerprint stored in one of two candidate buckets, so lookups touch two buckets and inserts may displace entries along a bounded kick chain.",
    useCases:
      "CuckooFilter stores a short fingerprint in one of two candidate buckets, which makes it the probabilistic filter to pick when deletions matter and the load factor is high. A lookup examines exactly two buckets plus a small overflow stash, so membership is O(1) in the number of slots touched — no scanning k independent slices — and delete() removes a fingerprint instead of decrementing shared counters. That combination is why cuckoo filters show up in network measurement and per-flow state, in cache admission with eviction, and in key-value stores that want a deletable on-disk membership index. The price is a hard capacity: buckets × bucketSize slots are allocated up front, and once the table and its stash are full add() returns false instead of growing, so the caller must rebuild into a larger filter. At high load factors inserts cascade fingerprints through the kick loop, bounded by maxKicks, and the false-positive rate is roughly 2 × bucketSize / 2^fingerprintBits, so a wider fingerprint buys accuracy at a memory cost. Against CountingBloomFilter it is usually more space-efficient for the same error rate and deletes natively, while against a HashSet it is far smaller but cannot enumerate or return the original keys — and it is not a Container at all: only fingerprints are stored, never the strings.",
    complexity: [
      { operation: "add", bound: "O(1) expected", note: "O(buckets · bucketSize) snapshot + O(maxKicks) kicks only when both candidate buckets are full" },
      { operation: "has / delete", bound: "O(bucketSize + |stash|)", note: "two candidate buckets plus a linear stash scan" },
      { operation: "space", bound: "O(buckets × bucketSize × fingerprintBits)", note: "plus the stash (max(8, 2% of slots)); fixed at construction" },
      { operation: "load factor", bound: "O(1)", note: "size / (buckets × bucketSize); inserts typically succeed up to about 0.95" },
      { operation: "serialize / validate", bound: "O(buckets · bucketSize)", note: "walks every slot and the stash" },
      { operation: "grow", bound: "not supported", note: "rebuild into a larger filter; add() returns false when full" },
    ],
    caveats: [
      "add() returns false when the kick loop and its stash cannot place the fingerprint, and capacity is fixed — grow by rebuilding. When BOTH candidate buckets were full the layout is restored; when only one was full, a failed add can leave the filter mutated (validate() reports the overflow), so treat false as a rebuild signal.",
      "Deleting a value that was never added can remove another member's identical fingerprint, which creates a false negative.",
      "Re-adding a value that is already present consumes a second slot: there is no membership check inside add().",
      "Only fingerprints are stored, never the original strings, so there is no enumeration and no way to recover the keys.",
      "The stash is scanned linearly by has() and delete(), so lookups drift above O(bucketSize) on a nearly full filter.",
      "loadFactor can exceed 1 because entries in the stash count toward size but not toward the slot total.",
      "false-positive rate is roughly 2 × bucketSize / 2^fingerprintBits — a configured estimate, not a proof.",
    ],
    tags: ["set", "filter", "probabilistic", "cuckoo", "fingerprint", "deletable", "buckets"],
    state: "plain",
  },

  factory: {
    create: (ctx) => {
      const filter = new CuckooFilter({
        buckets: BUCKETS,
        bucketSize: BUCKET_SIZE,
        fingerprintBits: FINGERPRINT_BITS,
        maxKicks: MAX_KICKS,
        seed: ctx.seed,
      });
      for (const value of SEED_VALUES) filter.add(value);
      return filter;
    },
    initialState:
      "16 buckets × 4 slots = 64 slots, 8-bit fingerprints, seeded with cat, dog, fox, owl and yak (5/64 slots used, load 7.8%). Each value is stored as a one-byte fingerprint in one of two candidate buckets — there is no hash count, just those two buckets — and the strings themselves are never kept. Keep adding: near a load of 0.95 add() starts returning false, and the overflow stash absorbs kick failures before that.",
  },

  methods: [
    {
      name: "add",
      signature: "add(value: string): boolean",
      doc: "Place the value's fingerprint in a candidate bucket, running the kick loop when the chosen bucket has no room; false when the filter cannot fit it.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const probe = probeOf(filter, value);
        const before = readLayout(filter);
        const result = filter.add(value);
        const after = readLayout(filter);
        const moved = changedBuckets(before, after);
        const candidates =
          probe === null ? [] : [probe.primary, probe.alternate];
        const grew = candidates.find(
          (index) => (after.buckets[index]?.length ?? 0) > (before.buckets[index]?.length ?? 0),
        );
        const touched =
          grew ??
          findFingerprint(after, probe) ??
          (moved.length === 1 ? moved[0] : null);
        const rolledBack =
          result === false &&
          moved.length === 0 &&
          after.stash.length === before.stash.length;
        const health = result === false ? filter.validate() : true;
        recordOp(filter, {
          op: "add",
          value,
          probe,
          result,
          movedBuckets: moved,
          touched,
          inStash: after.stash.length > before.stash.length,
          stashBefore: before.stash.length,
          stashAfter: after.stash.length,
          rolledBack,
          health: health === true ? null : String(health),
        });
        return result;
      },
      resultKind: "boolean",
      mutates: true,
      note:
        "Returns false when the entry cannot be placed. When both candidate buckets were full the library restores the layout; on the partial-full path a false can leave the filter mutated, so rebuild after a rejection.",
    },
    {
      name: "has",
      signature: "has(value: string): boolean",
      doc: "Look for the fingerprint in the two candidate buckets and then the overflow stash.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const probe = probeOf(filter, value);
        const layout = readLayout(filter);
        const result = filter.has(value);
        const bucket = findFingerprint(layout, probe);
        recordOp(filter, {
          op: "has",
          value,
          probe,
          result,
          movedBuckets: [],
          touched: bucket,
          inStash:
            result &&
            bucket === null &&
            (probe === null ||
              layout.stash.some((entry) => entry.fingerprint === probe.fingerprint)),
          stashBefore: layout.stash.length,
          stashAfter: layout.stash.length,
        });
        return result;
      },
      resultKind: "boolean",
      note: "True means “a fingerprint like this is here” — another string with the same fingerprint also answers true.",
    },
    {
      name: "delete",
      signature: "delete(value: string): boolean",
      doc: "Remove the first matching fingerprint from a candidate bucket or the stash; false when absent.",
      params: [filterValueParam],
      invoke: (filter, args) => {
        const value = arg<string>(args, 0, "value");
        const probe = probeOf(filter, value);
        const before = readLayout(filter);
        const result = filter.delete(value);
        const after = readLayout(filter);
        const moved = changedBuckets(before, after);
        const shrank = [probe?.primary ?? -1, probe?.alternate ?? -1].find(
          (index) =>
            index >= 0 &&
            (after.buckets[index]?.length ?? 0) < (before.buckets[index]?.length ?? 0),
        );
        recordOp(filter, {
          op: "delete",
          value,
          probe,
          result,
          movedBuckets: moved,
          touched:
            shrank ??
            (moved.length === 1 ? moved[0] : null) ??
            null,
          inStash: result && after.stash.length < before.stash.length,
          stashBefore: before.stash.length,
          stashAfter: after.stash.length,
        });
        return result;
      },
      resultKind: "boolean",
      mutates: true,
      note:
        "Deleting a value that was never inserted can evict another member's identical fingerprint — a false negative.",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Reallocate every bucket as empty and drop the overflow stash.",
      invoke: (filter) => {
        filter.clear();
        recordOp(filter, {
          op: "clear",
          movedBuckets: [],
          touched: null,
          inStash: false,
          stashBefore: 0,
          stashAfter: 0,
        });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Re-derive each entry's candidate buckets and recount slots and stash against size.",
      invoke: (filter) => filter.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record with the flat entry list and the exact bucket/stash layout.",
      invoke: (filter) => filter.serialize(),
      resultKind: "string",
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of stored fingerprints, including entries held in the stash.",
      invoke: (filter) => filter.size,
      resultKind: "number",
    },
    {
      name: "buckets",
      signature: "get buckets(): number",
      doc: "Bucket count actually in use — the requested count rounded up to a power of two.",
      invoke: (filter) => filter.buckets,
      resultKind: "number",
    },
    {
      name: "fingerprintBits",
      signature: "get fingerprintBits(): number",
      doc: "Width of each stored fingerprint; the false-positive rate is roughly 2·bucketSize / 2^f.",
      invoke: (filter) => filter.fingerprintBits,
      resultKind: "number",
    },
    {
      name: "loadFactor",
      signature: "get loadFactor(): number",
      doc: "size / (buckets × bucketSize); may exceed 1 when the stash holds entries.",
      invoke: (filter) => filter.loadFactor,
      resultKind: "number",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: string | object): CuckooFilter",
      doc: "Rebuild the filter from the layout recorded by serialize(), or re-insert the flat entry list.",
      params: [serializedParam],
      invoke: (args) => CuckooFilter.deserialize(arg<string>(args, 0, "json")),
      returnsInstance: true,
      formatResult: (value) => {
        const filter = value as CuckooFilter;
        return `CuckooFilter  ${filter.buckets} buckets × ${readLayout(filter).bucketSize} · ${filter.size} fingerprint(s) · load ${pct(filter.loadFactor)} · validate() ${String(filter.validate())}\n\nRebuilt from the record; “Use as live instance” to inspect the buckets.`;
      },
    },
  ],

  visualizer: {
    view: "Buckets + fingerprints",
    note: "Buckets, slots and the overflow stash are the real layout from serialize(). Candidate buckets for the last key are recomputed by the filter's own primaryIndex/altIndex (read-only). Only fingerprints exist here: the original strings are not recoverable, which is the whole space saving.",
    render(host, filter) {
      const layout = readLayout(filter);
      const op = lastOp(filter);
      const probe = op?.probe ?? null;
      const story = describeOp(op, layout);
      const slots = layout.bucketCount * layout.bucketSize;
      const filled = layout.buckets.reduce((total, bucket) => total + bucket.length, 0);

      compose(host, [
        {
          title: `${layout.bucketCount} buckets × ${layout.bucketSize} slots = ${slots} · ${layout.size} fingerprint(s) · load ${pct(filter.loadFactor)} · stash ${layout.stash.length}/${stashBound(layout)} · ${op === undefined ? "no operation yet" : `last ${op.op}(${op.value ?? ""})`}`,
          render: (parent) => {
            renderBucketMap(parent, layout, {
              probe,
              touched: op?.touched ?? null,
              moved: op?.movedBuckets ?? [],
            });
            const chips: { text: string; tone: "hot" | "bad" | "good" | "dim" }[] = [];
            if (probe !== null) {
              chips.push({
                text: `"${op?.value ?? ""}" → fp ${fpLabel(probe.fingerprint)} · primary b${probe.primary} · alternate b${probe.alternate}`,
                tone: "hot",
              });
            }
            chips.push({ text: story.summary, tone: story.tone });
            parent.append(chipRow(chips));
            if (op?.op === "add" && op.result === false && op.rolledBack === false) {
              parent.append(
                htmlEl("p", {
                  className: "viz-caption",
                  text: `Rejected add left the filter mutated: the stash holds ${layout.stash.length} of a bound of ${stashBound(layout)} and validate() reports “${op.health ?? "unknown"}”. The library only snapshots for rollback when BOTH candidate buckets are full; when just one is full, a kick-chain failure returns false without restoring. Clear or rebuild to recover.`,
                }),
              );
            }
            parent.append(
              statTiles([
                { label: "slots", value: `${filled} filled / ${slots}` },
                { label: "load factor", value: pct(filter.loadFactor), hint: "size / slots; can exceed 100% via the stash" },
                { label: "fingerprint", value: `${filter.fingerprintBits} bits` },
                { label: "stash", value: `${layout.stash.length} / ${stashBound(layout)}`, hint: "max(8, 2% of slots), scanned linearly" },
                { label: "max kicks", value: String(layout.maxKicks) },
                { label: "est. false-positive", value: pct(estimateFalsePositive(layout)), hint: "≈ 2·bucketSize / (2^f - 1)" },
              ]),
            );
            parent.append(
              htmlEl("div", {
                className: "viz-caption",
                text: "Amber outline = the key's two candidate buckets. Green outline = the bucket the last operation actually touched. Dashed amber = a bucket whose slots changed during a kick.",
              }),
            );
          },
        },
        gridBlock(
          "the two candidate buckets for the last key",
          probe === null
            ? [["—", "—", "—", "—"]]
            : [probe.primary, probe.alternate].map((index, order) => {
                const bucket = layout.buckets[index] ?? [];
                return [
                  order === 0 ? "primary" : "alternate",
                  `b${index}`,
                  `${bucket.length} / ${layout.bucketSize}`,
                  bucket.length === 0 ? "—" : bucket.map((entry) => fpLabel(entry.fingerprint)).join(" "),
                ];
              }),
          ["role", "bucket", "slots used", "fingerprints"],
          {
            caption:
              "The alternate bucket is primary XOR mix32(fingerprint) masked with buckets-1, so it can be recomputed from the fingerprint alone during a kick — partial-key cuckoo hashing. Run has/delete/add on a value to fill this table.",
          },
        ),
        gridBlock(
          "overflow stash",
          layout.stash.length === 0
            ? [["—", "—", "—"]]
            : layout.stash.map((entry, index) => [
                String(index),
                fpLabel(entry.fingerprint),
                String(entry.hash),
              ]),
          ["slot", "fingerprint", "full hash"],
          {
            caption: `Entries the kick loop could not place live here (bound ${stashBound(layout)}). has() and delete() scan it linearly, and add() returns false rather than overflow it.`,
          },
        ),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (filter) => {
    const layout = readLayout(filter);
    const op = lastOp(filter);
    const slots = layout.bucketCount * layout.bucketSize;
    const filled = layout.buckets.reduce((total, bucket) => total + bucket.length, 0);
    const health = filter.validate();
    return [
      { label: "buckets", value: `${layout.bucketCount} × ${layout.bucketSize}` },
      { label: "slots", value: `${filled} filled / ${slots}` },
      { label: "size", value: String(filter.size), hint: "includes stash entries" },
      { label: "load factor", value: pct(filter.loadFactor), hint: "size / slots; may exceed 100% via the stash" },
      { label: "fingerprint bits", value: String(filter.fingerprintBits) },
      { label: "max kicks", value: String(layout.maxKicks), hint: "bound on the displacement chain" },
      { label: "stash", value: `${layout.stash.length} / ${stashBound(layout)}` },
      { label: "seed", value: String(layout.seed) },
      {
        label: "est. false-positive",
        value: pct(estimateFalsePositive(layout)),
        hint: "≈ 2·bucketSize / (2^fingerprintBits - 1); a configured estimate",
      },
      {
        label: "last op",
        value: op === undefined ? "—" : `${op.op}(${op.value ?? ""})${op.op === "add" ? (op.result === false ? " → false (full)" : " → true") : ""}`,
      },
      ...(health === true
        ? []
        : [{ label: "validate()", value: String(health), hint: "the filter is inconsistent; clear or rebuild" }]),
    ];
  },
});
