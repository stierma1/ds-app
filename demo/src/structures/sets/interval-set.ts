/**
 * IntervalSet — a set of integers stored as sorted, disjoint, non-adjacent closed intervals.
 *
 * A table cannot show this well, so the view is a custom SVG number line: one bar per stored
 * interval, a coverage strip over the integer range, and a translucent band for the range the last
 * operation touched.
 */
import { IntervalSet } from "@ds/sets/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  haloText,
  hostWidth,
  htmlEl,
  renderEmpty,
  svgEl,
  svgRoot,
  theme,
  toneColors,
} from "../../viz/index.ts";
import { binarySetMethods, fmt, jsonParam, numberParam } from "./common.ts";
import { renderGrid } from "../../viz/index.ts";
import { lastOp, tracked } from "./last-op.ts";

type Interval = readonly [number, number];

const SEED_INTERVALS: readonly Interval[] = [
  [1, 3],
  [7, 9],
  [12, 15],
  [20, 20],
];

const intervalParam: ParamDescriptor = jsonParam(
  "value",
  "Interval",
  "[2, 5]",
  "JSON pair [lo, hi]. add/delete/has treat it as a range of coverage, not as exact-interval identity.",
);

const otherParam = jsonParam(
  "other",
  "Iterable<Interval>",
  "[[4, 8], [14, 22]]",
  "JSON array of [lo, hi] pairs; it is normalized into a temporary IntervalSet first.",
);

const loParam = numberParam("lo", "Inclusive lower endpoint (integer).", "4");
const hiParam = numberParam("hi", "Inclusive upper endpoint (integer, ≥ lo).", "8");

interface Band {
  lo: number;
  hi: number;
  label: string;
}

/** Turn the last recorded operation into a range band for the drawing. */
function bandFrom(op: { op: string; value?: unknown; other?: unknown } | undefined): Band | null {
  if (op === undefined) return null;
  if (Array.isArray(op.value) && typeof op.value[0] === "number" && typeof op.value[1] === "number") {
    return { lo: op.value[0], hi: op.value[1], label: `${op.op}(${op.value[0]}, ${op.value[1]})` };
  }
  if (typeof op.value === "number" && typeof op.other === "number") {
    return { lo: op.value, hi: op.other, label: `${op.op}(${op.value}, ${op.other})` };
  }
  if (typeof op.value === "number") {
    return { lo: op.value, hi: op.value, label: `${op.op}(${op.value})` };
  }
  return null;
}

export const intervalSet = defineStructure<IntervalSet>({
  meta: {
    id: "interval-set",
    name: "IntervalSet",
    module: "sets",
    phase: 2,
    family: "Interval set (disjoint ranges)",
    summary:
      "Set of integers kept as a sorted array of disjoint, non-adjacent closed intervals: a run of consecutive integers costs one entry regardless of length, and membership is a binary search on interval starts.",
    useCases:
      "IntervalSet is the compact representation for address ranges, time windows, permission spans and any domain where the members arrive as contiguous runs: ten thousand consecutive integers cost one [lo, hi] pair instead of ten thousand bits or entries. It gives O(log n) hasValue/containsInterval by binary search and instant coalescing — adding [1,5] then [6,9] leaves a single [1,9]. The trade-off against BitSet is that the interval count, not the covered count, drives cost: sparse single values are one interval each, while BitSet pays a bit per universe value and does word-parallel algebra. Against SortedArraySet it trades per-element access for run compression. Adding splices the array (O(n) shifting) and removing rebuilds it, so choose IntervalSet for range-shaped data with far more queries than edits.",
    complexity: [
      { operation: "hasValue / containsInterval", bound: "O(log n)", note: "binary search on interval starts, one bound check" },
      { operation: "addInterval", bound: "O(log n + k) + O(n)", note: "absorbs k overlapping/touching intervals, then splices" },
      { operation: "removeInterval", bound: "O(n)", note: "rebuilds the whole array, splitting at most two intervals" },
      { operation: "union", bound: "O(m(n + m)) worst", note: "re-adds every interval, each possibly splicing" },
      { operation: "intersection", bound: "O(n + m) after normalization", note: "two-pointer sweep over the interval lists" },
      { operation: "space", bound: "O(n) intervals", note: "independent of how many integers are covered" },
    ],
    caveats: [
      "`size` counts INTERVALS, not covered integers — [1, 1000] is size 1.",
      "has([2, 3]) asks whether one stored interval covers the whole range, not whether each endpoint is present.",
      "Touching intervals are coalesced on insert ([1, 2] + [3, 4] becomes [1, 4]); you cannot keep them separate.",
      "removeInterval rebuilds the array even when nothing overlaps, so a delete-heavy workload is O(n) per call.",
    ],
    tags: ["set", "intervals", "ranges", "coverage", "number line"],
  },

  factory: {
    create: () => {
      const set = new IntervalSet();
      for (const [lo, hi] of SEED_INTERVALS) set.addInterval(lo, hi);
      return set;
    },
    initialState:
      "4 intervals: [1,3], [7,9], [12,15] and the single point [20,20] — 11 covered integers in 4 entries. Run addInterval(4, 6) and watch [1,3] and [7,9] coalesce.",
  },

  methods: [
    {
      name: "addInterval",
      signature: "addInterval(lo: number, hi: number): boolean",
      doc: "Add a closed range, coalescing every interval it overlaps or touches; false when already covered.",
      params: [loParam, hiParam],
      invoke: (set, args) => set.addInterval(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "removeInterval",
      signature: "removeInterval(lo: number, hi: number): boolean",
      doc: "Remove a closed range, splitting any interval that straddles it; O(n) rebuild.",
      params: [loParam, hiParam],
      invoke: (set, args) => set.removeInterval(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "containsInterval",
      signature: "containsInterval(lo: number, hi: number): boolean",
      doc: "True when a single stored interval covers the whole range.",
      params: [loParam, hiParam],
      invoke: (set, args) => set.containsInterval(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi")),
      resultKind: "boolean",
    },
    {
      name: "hasValue",
      signature: "hasValue(value: number): boolean",
      doc: "Membership test for one integer, O(log n).",
      params: [numberParam("value", "Integer to test.", "8")],
      invoke: (set, args) => set.hasValue(arg<number>(args, 0, "value")),
      resultKind: "boolean",
    },
    {
      name: "intervals",
      signature: "intervals(): IterableIterator<Interval>",
      doc: "Snapshot iterator over the stored [lo, hi] pairs in ascending order.",
      invoke: (set) => set.intervals(),
      resultKind: "iterator",
      note: "Same data as toArray(); mutating mid-iteration throws ConcurrentModificationError.",
    },
    ...tracked<IntervalSet>([
      {
        name: "add",
        signature: "add(value: Interval): boolean",
        doc: "Alias for addInterval(value[0], value[1]).",
        params: [intervalParam],
        invoke: (set, args) => {
          const value = arg<Interval>(args, 0, "value");
          return set.add(value);
        },
        resultKind: "boolean",
        mutates: true,
      },
      {
        name: "delete",
        signature: "delete(value: Interval): boolean",
        doc: "Alias for removeInterval(value[0], value[1]).",
        params: [intervalParam],
        invoke: (set, args) => {
          const value = arg<Interval>(args, 0, "value");
          return set.delete(value);
        },
        resultKind: "boolean",
        mutates: true,
      },
      {
        name: "has",
        signature: "has(value: Interval): boolean",
        doc: "Coverage test: true when one stored interval contains the whole range.",
        params: [intervalParam],
        invoke: (set, args) => {
          const value = arg<Interval>(args, 0, "value");
          return set.has(value);
        },
        resultKind: "boolean",
      },
      {
        name: "clear",
        signature: "clear(): void",
        doc: "Remove every interval.",
        invoke: (set) => set.clear(),
        resultKind: "void",
        mutates: true,
      },
      {
        name: "toArray",
        signature: "toArray(): Interval[]",
        doc: "Fresh array of [lo, hi] pairs, ascending.",
        invoke: (set) => set.toArray(),
        resultKind: "list",
      },
      {
        name: "isEmpty",
        signature: "isEmpty(): boolean",
        doc: "True when no interval is stored.",
        invoke: (set) => set.isEmpty(),
        resultKind: "boolean",
      },
      {
        name: "validate",
        signature: "validate(): true | string",
        doc: "Check ordering, orientation, and that no two neighbours overlap or touch.",
        invoke: (set) => set.validate(),
      },
      {
        name: "serialize",
        signature: "serialize(): string",
        doc: "JSON record of the intervals.",
        invoke: (set) => set.serialize(),
        resultKind: "string",
      },
      {
        name: "[Symbol.iterator]()",
        signature: "[Symbol.iterator](): IterableIterator<Interval>",
        doc: "Iterate the intervals; an alias for intervals().",
        invoke: (set) => set[Symbol.iterator](),
        resultKind: "iterator",
      },
    ]),
    ...tracked(binarySetMethods<Interval>(otherParam, (raw) => raw as Iterable<Interval>)),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json): IntervalSet",
      doc: "Rebuild the set from the interval list recorded by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"IntervalSet","version":1,"values":[[1,3],[7,9]]}',
          description: "Serialized IntervalSet record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return IntervalSet.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Number line",
    note: "Custom SVG: every bar is one stored interval, the coverage strip is the actual membership of each integer, and the band marks the range the last operation touched.",
    render(host, set) {
      const intervals = set.toArray();
      const op = lastOp(set);
      const band = bandFrom(op);
      if (intervals.length === 0 && band === null) {
        renderEmpty(host, "empty interval set");
        return;
      }
      const los = intervals.map(([lo]) => lo).concat(band === null ? [] : [band.lo]);
      const his = intervals.map(([, hi]) => hi).concat(band === null ? [] : [band.hi]);
      const min = Math.min(0, ...los);
      const max = Math.max(...his, min + 1);
      const span = Math.max(1, max - min + 1);
      const width = Math.max(hostWidth(host), 520);
      const plot = width - 60;
      const barTop = 48;
      const rowH = 24;
      const height = barTop + intervals.length * rowH + 56;
      const x = (value: number): number => 34 + ((value - min) / span) * plot;
      const root = htmlEl("div");
      const chartHost = htmlEl("div");
      const tableHost = htmlEl("div");
      root.append(chartHost, tableHost);
      host.replaceChildren(root);
      host.classList.add("viz-host-scroll");
      const svg = svgRoot(chartHost, width, height);

      // Coverage strip: one cell per integer (only when the range stays readable).
      const covered = new Set<number>();
      for (const [lo, hi] of intervals) {
        for (let value = lo; value <= hi; value += 1) covered.add(value);
      }
      const cellW = plot / span;
      if (span <= 160 && cellW >= 3) {
        for (let value = min; value <= max; value += 1) {
          const on = covered.has(value);
          svg.append(
            svgEl("rect", {
              x: x(value),
              y: 18,
              width: Math.max(1, cellW - 1),
              height: 14,
              rx: 2,
              fill: on ? theme.accent : theme.grid,
              opacity: on ? 0.85 : 1,
            }),
          );
        }
        svg.append(
          svgEl(
            "text",
            { x: 4, y: 28, fill: theme.faint, "font-family": theme.mono, "font-size": 9 },
            ["cover"],
          ),
        );
      }

      if (band !== null) {
        svg.append(
          svgEl("rect", {
            x: x(band.lo),
            y: 14,
            width: Math.max(2, x(band.hi + 1) - x(band.lo)),
            height: barTop + intervals.length * rowH + 4 - 14,
            fill: theme.hotSoft,
            stroke: theme.hot,
            "stroke-dasharray": "4 3",
            "stroke-width": 1,
            rx: 3,
          }),
        );
        svg.append(
          svgEl(
            "text",
            {
              x: Math.min(width - 8, Math.max(8, x(band.lo))),
              y: height - 12,
              fill: theme.hot,
              "font-family": theme.mono,
              "font-size": 10,
              "text-anchor": x(band.lo) > width * 0.7 ? "end" : "start",
            },
            [band.label],
          ),
        );
      }

      intervals.forEach(([lo, hi], index) => {
        const y = barTop + index * rowH;
        const colors = toneColors("normal");
        svg.append(
          svgEl("rect", {
            x: x(lo),
            y,
            width: Math.max(3, x(hi + 1) - x(lo)),
            height: 16,
            rx: 4,
            fill: colors.fill,
            stroke: theme.accentLine,
            "stroke-width": 1.4,
          }),
        );
        svg.append(haloText(x(lo) + 4, y + 8, `[${lo}, ${hi}]`, { size: 10, mono: true, anchor: "start" }));
      });

      // Axis with ticks.
      svg.append(
        svgEl("line", {
          x1: 34,
          y1: barTop + intervals.length * rowH + 12,
          x2: width - 26,
          y2: barTop + intervals.length * rowH + 12,
          stroke: theme.line,
          "stroke-width": 1,
        }),
      );
      const step = span <= 24 ? 1 : span <= 60 ? 5 : Math.ceil(span / 12);
      for (let value = Math.ceil(min / step) * step; value <= max; value += step) {
        svg.append(
          svgEl("line", {
            x1: x(value),
            y1: barTop + intervals.length * rowH + 12,
            x2: x(value),
            y2: barTop + intervals.length * rowH + 17,
            stroke: theme.faint,
            "stroke-width": 1,
          }),
        );
        svg.append(
          svgEl(
            "text",
            {
              x: x(value),
              y: barTop + intervals.length * rowH + 30,
              "text-anchor": "middle",
              fill: theme.muted,
              "font-family": theme.mono,
              "font-size": 9,
            },
            [String(value)],
          ),
        );
      }

      const coveredCount = covered.size;
      const caption = htmlEl("div", {
        className: "viz-caption",
        text: `${intervals.length} interval(s) · ${coveredCount} integer(s) covered of ${span} in view${band === null ? "" : ` · last op ${band.label}`}`,
      });
      root.insertBefore(caption, chartHost);
      renderGrid(
        tableHost,
        intervals.length === 0
          ? [["—", "—", "—", "—"]]
          : intervals.map(([lo, hi], index) => [
              String(index),
              `[${lo}, ${hi}]`,
              String(hi - lo + 1),
              index > 0 ? `gap ${lo - intervals[index - 1][1] - 1}` : "—",
            ]),
        {
          headers: ["interval", "range", "integers", "gap before"],
          caption:
            "a run of consecutive integers is one row: that is the whole point. `size` counts these rows, not the integers they cover.",
        },
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (set) => {
    const intervals = set.toArray();
    const covered = intervals.reduce((total, [lo, hi]) => total + (hi - lo + 1), 0);
    const gaps = intervals.slice(1).reduce((total, [lo], index) => total + (lo - intervals[index][1] - 1), 0);
    const op = lastOp(set);
    return [
      { label: "size", value: String(set.size), hint: "number of INTERVALS, not of integers" },
      { label: "integers covered", value: String(covered) },
      { label: "gaps", value: String(gaps), hint: "uncovered integers between stored intervals" },
      {
        label: "span",
        value: intervals.length === 0 ? "—" : `${intervals[0][0]} … ${intervals[intervals.length - 1][1]}`,
      },
      { label: "compression", value: fmt(covered === 0 ? 0 : covered / Math.max(1, set.size), 1), hint: "integers per stored interval" },
      { label: "last op", value: op === undefined ? "—" : op.op },
    ];
  },
});
