/**
 * SortedArraySet — unique elements in one sorted array under a comparator.
 *
 * The drawing is a sorted strip with the binary-search trace of the last lookup: which midpoint was
 * compared, what the comparison said, and the final lower bound. `mergeSortedRuns` (a module-level
 * generator for k-way merges) is exposed as a static entry point here, its natural home.
 */
import { SortedArraySet, mergeSortedRuns } from "@ds/sets/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  binarySetMethods,
  compose,
  containerSetMethods,
  gridBlock,
  jsonParam,
  numberParam,
  valueParam,
} from "./common.ts";
import { lastOp, tracked } from "./last-op.ts";

const SEED_VALUES: readonly number[] = [7, 3, 11, 3, 5, 19, 2];

/** The library's Comparator<E>, kept local so this adapter needs no deep import into src/core. */
type Comparator<E> = (a: E, b: E) => number;

const compareParam: ParamDescriptor = {
  name: "compare",
  type: "(a, b) => number",
  required: false,
  kind: "enum",
  default: "numeric ascending",
  choices: [
    { label: "numeric ascending", value: "asc" },
    { label: "numeric descending", value: "desc" },
    { label: "string (lexicographic)", value: "string" },
  ],
  description: "Comparator for the merge. Only `enum` params honour a custom parser.",
  parse: (raw) => {
    switch (raw) {
      case "desc":
        return (a: unknown, b: unknown) => Number(b) - Number(a);
      case "string":
        return (a: unknown, b: unknown) => String(a).localeCompare(String(b));
      default:
        return (a: unknown, b: unknown) => Number(a) - Number(b);
    }
  },
};

const otherParam = jsonParam(
  "other",
  "Iterable<E>",
  "[3, 4, 5]",
  "JSON array of elements. It is sorted and de-duplicated with this set's comparator before the merge.",
);

const indexParam = numberParam("index", "0-based position; out of range returns undefined.", "0");

interface TraceStep {
  low: number;
  high: number;
  mid: number;
  order: number;
}

/** The exact binary search the class runs: lower bound, one comparison per step. */
function lowerBoundTrace(
  items: readonly unknown[],
  value: unknown,
  compare: Comparator<unknown>,
): { index: number; steps: TraceStep[] } {
  let low = 0;
  let high = items.length;
  const steps: TraceStep[] = [];
  while (low < high) {
    const mid = (low + high) >>> 1;
    const order = compare(items[mid], value);
    steps.push({ low, high, mid, order });
    if (order < 0) low = mid + 1;
    else high = mid;
  }
  return { index: low, steps };
}

export const sortedArraySet = defineStructure<SortedArraySet<unknown>>({
  meta: {
    id: "sorted-array-set",
    name: "SortedArraySet",
    module: "sets",
    phase: 2,
    family: "Sorted array set",
    summary:
      "Set of unique elements kept in one sorted array under a comparator: O(log n) binary-search lookup, O(1) min/max and at(index), ordered iteration with no sort step, and splicing inserts.",
    useCases:
      "SortedArraySet is the set to pick when you need both membership and order from one structure: min, max and at(index) are O(1) array reads, iteration is already sorted, and range-style scans never pay for a sort. That makes it a good fit for small-to-medium ordered catalogs, leaderboards that are rebuilt in bulk, and the sorted run of a merge — the module's k-way merge generator is exported from this adapter for exactly that reason. The trade-off against HashSet is insertion cost: add and delete binary-search in O(log n) but then splice the array, shifting O(n) elements, so it is a poor choice for a hot insert stream. Against a balanced tree it gives up O(log n) insert/delete in exchange for contiguity, O(1) rank access and much simpler code. Choose it when reads and order dominate and the set is rebuilt rarely or appended in ascending order.",
    complexity: [
      { operation: "has / indexOf", bound: "O(log n)", note: "lower-bound binary search; no allocation" },
      { operation: "add / delete", bound: "O(log n) + O(n)", note: "search plus a splice that shifts elements" },
      { operation: "min / max / at(index)", bound: "O(1)", note: "direct array access — trees cannot do this" },
      { operation: "union / intersection / difference", bound: "O(n + m)", note: "two-pointer merge; O(m log m) if other must be sorted first" },
      { operation: "iteration", bound: "O(n)", note: "ascending, snapshot copy" },
      { operation: "mergeSortedRuns (k runs)", bound: "O(N log k)", note: "lazy heap merge, O(k) extra memory" },
    ],
    caveats: [
      "add/delete splice the backing array, so they are O(n) in the worst case no matter how fast the search is.",
      "The comparator must be consistent: a comparator that reports two different values as equal silently drops one of them.",
      "Binary algebra sorts and de-duplicates any `other` that is not a SortedArraySet with this same comparator — O(m log m) before the linear merge.",
      "Ordered access means elements are compared, not hashed: no O(1) expected lookup, and structural keys need an explicit comparator.",
    ],
    tags: ["set", "sorted array", "binary search", "ordered", "k-way merge"],
  },

  factory: {
    create: () => {
      const set = new SortedArraySet<unknown>();
      // Duplicates are deliberate: add() returns false for the second 3.
      for (const value of SEED_VALUES) set.add(value);
      return set;
    },
    initialState:
      "Inserted 7, 3, 11, 3, 5, 19, 2 in that order; the set holds 2, 3, 5, 7, 11, 19 (the duplicate 3 was rejected). Run has(11) to see the binary-search trace.",
  },

  methods: [
    ...tracked(containerSetMethods<unknown>(valueParam("E", "11", "Element to add/remove/test. JSON is parsed."), "Snapshots a copy of the sorted array; mutating mid-iteration throws ConcurrentModificationError.")),
    {
      name: "min",
      signature: "min(): E | undefined",
      doc: "Smallest element in O(1), or undefined when empty.",
      invoke: (set) => set.min(),
    },
    {
      name: "max",
      signature: "max(): E | undefined",
      doc: "Largest element in O(1), or undefined when empty.",
      invoke: (set) => set.max(),
    },
    {
      name: "at",
      signature: "at(index: number): E | undefined",
      doc: "Element at a 0-based index in O(1) — random access no tree-based ordered set offers.",
      params: [indexParam],
      invoke: (set, args) => set.at(arg<number>(args, 0, "index")),
    },
    {
      name: "indexOf",
      signature: "indexOf(value: E): number",
      doc: "Index of a value by binary search, or -1 when absent.",
      params: [valueParam("E", "11", "Value to locate; the drawing shows the search trace.")],
      invoke: (set, args) => set.indexOf(arg(args, 0, "value")),
      resultKind: "number",
    },
    ...tracked(binarySetMethods<unknown>(otherParam, (raw) => raw as Iterable<unknown>)),
  ],

  statics: [
    {
      name: "mergeSortedRuns",
      signature: "static mergeSortedRuns<E>(runs, compare, { unique? }): IterableIterator<E>",
      doc: "Lazy k-way merge of already-sorted runs through a min-heap: O(N log k) for N elements in k runs, O(k) extra memory, ties broken by run order so it is stable.",
      params: [
        jsonParam("runs", "Iterable<Iterable<E>>", "[[1, 4, 7], [2, 3, 9]]", "JSON array of sorted arrays. Each run is validated as it is consumed."),
        compareParam,
        {
          name: "unique",
          type: "boolean",
          required: false,
          kind: "boolean",
          description: "Collapse consecutive equal values (comparator returns 0) into the first.",
        },
      ],
      invoke: (args) => {
        const runs = arg<unknown[][]>(args, 0, "runs");
        const compare =
          optArg<Comparator<unknown>>(args, 1) ??
          ((a: unknown, b: unknown) => Number(a) - Number(b));
        const unique = optArg<boolean>(args, 2) ?? false;
        return mergeSortedRuns(runs, compare, { unique });
      },
      resultKind: "iterator",
    },
    {
      name: "deserialize",
      signature: "static deserialize<E>(json, compare?): SortedArraySet<E>",
      doc: "Rebuild a set from the values recorded by serialize(), re-inserting each one.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SortedArraySet","version":1,"values":[2,3,5]}',
          description: "Serialized SortedArraySet record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return SortedArraySet.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Sorted strip + binary-search trace",
    note: "The strip is toArray() (the real sorted array); the trace re-runs the class's own lower-bound search with its own comparator, so the midpoints shown are the ones it compared.",
    render(host, set) {
      const items = set.toArray();
      const compare = set.compare as Comparator<unknown>;
      const op = lastOp(set);
      const searched = op !== undefined && (op.op === "has" || op.op === "indexOf" || op.op === "add" || op.op === "delete") ? op.value : undefined;
      const trace = searched === undefined ? null : lowerBoundTrace(items, searched, compare);
      const mids = new Set(trace?.steps.map((step) => step.mid) ?? []);
      const windowLow = trace === null ? 0 : trace.steps.length === 0 ? 0 : trace.index;
      const found = trace !== null && trace.index < items.length && compare(items[trace.index], searched) === 0;

      const cells: SequenceCell[] = items.map((value, index) => ({
        label: String(value),
        sub: mids.has(index) ? "mid" : undefined,
        tone: mids.has(index)
          ? "hot"
          : trace !== null && (index < windowLow || index > (trace.steps.at(-1)?.high ?? items.length))
            ? "dim"
            : "normal",
      }));

      const steps = trace?.steps ?? [];
      compose(host, [
        gridBlock(
          `${items.length} element(s) in ascending order · min ${String(set.min() ?? "—")} · max ${String(set.max() ?? "—")}`,
          steps.length === 0
            ? [["—", "—", "—", "—", "no search yet — run has(11) or indexOf(11)"]]
            : steps.map((step, index) => [
                String(index + 1),
                String(step.low),
                String(step.high),
                String(step.mid),
                `${String(items[step.mid])} ${step.order < 0 ? "<" : step.order > 0 ? ">" : "="} ${String(searched)}`,
                step.order < 0 ? "low = mid + 1" : step.order > 0 ? "high = mid" : "equal → lower bound",
              ]),
          ["step", "low", "high", "mid", "compare(mid, value)", "action"],
          {
            caption:
              trace === null
                ? "each step halves the window: O(log n) comparisons, then the result is a plain array index."
                : `${String(op?.op)}(${String(searched)}) → ${steps.length} comparison(s) · lowerBound ${trace.index} · ${found ? "found at that index" : "absent"}`,
          },
        ),
        {
          title: "sorted array (hot cells are the compared midpoints)",
          render: (parent) =>
            renderSequence(parent, cells, {
              maxCells: 64,
              emptyLabel: "empty set",
              pointers:
                trace === null
                  ? []
                  : [
                      { index: Math.min(trace.index, Math.max(0, items.length - 1)), label: "lowerBound", tone: "accent" as const },
                      ...(steps.length > 0
                        ? [{ index: steps[steps.length - 1].mid, label: "last mid", tone: "hot" as const }]
                        : []),
                    ],
            }),
        },
        {
          title: "why the array is the right and wrong choice",
          render: (parent) => {
            parent.textContent =
              "min/max/at(index) are O(1) because the data is contiguous and sorted; add/delete pay O(n) for the splice because contiguity must be preserved.";
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (set) => {
    const op = lastOp(set);
    return [
      { label: "size", value: String(set.size) },
      { label: "min / max", value: `${String(set.min() ?? "—")} / ${String(set.max() ?? "—")}` },
      { label: "comparator", value: "this.compare", hint: "the resolved Comparator<E> instance method calls use" },
      {
        label: "last search",
        value: op === undefined || op.value === undefined ? "—" : `${op.op}(${String(op.value)})`,
      },
      { label: "backing", value: "one sorted array", hint: "iteration needs no sort; add/delete splice" },
    ];
  },
});
