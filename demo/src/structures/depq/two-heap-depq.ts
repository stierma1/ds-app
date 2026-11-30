/**
 * TwoHeapDepq — a min heap and a max heap over the same tagged entries, with lazy deletion.
 *
 * The class exposes neither heap: `toArray()` walks the private min heap and skips entries that a
 * pop marked inactive. So this page shows exactly that exposed order, a sorted-for-display copy for
 * the two ends, and a labelled sketch of the documented two-heap design. No invented node shapes.
 */
import { TwoHeapDepq } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty, renderSequence, renderText } from "../../viz/index.ts";
import { cellsFromValues } from "../../viz/index.ts";
import type { SequencePointer } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  clearParts,
  depqMethods,
  depqStatics,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

const DESIGN_SKETCH = `        push(value)
             │
             ▼
      ┌──────────────┐
      │ tagged entry │   { value, id, active }
      └───┬──────┬───┘
          │      │
          ▼      ▼
     min heap  max heap ── peekMax() O(1) amortized
     peekMin() O(1) amortized
          │      │
   popMin() ─────┴──────► marks the entry inactive;
                          the max heap skips it when it
                          surfaces at the top

  Both heaps stay within 2 · size + 32 entries; a heap past
  that bound is rebuilt from its live entries, which charges
  the stale work to the pops that created it.`;

export const twoHeapDepq = defineStructure<DepqInstance>({
  meta: {
    id: "two-heap-depq",
    name: "TwoHeapDepq",
    module: "depq",
    phase: 3,
    family: "Dual-heap DEPQ (lazy deletion)",
    summary:
      "A min heap and a max heap holding the same tagged entries: a pop from one side marks the entry inactive, and the other heap discards it lazily when it reaches the top.",
    useCases:
      "Reach for the two-heap DEPQ when correctness and obviousness matter more than a constant factor: it keeps a min heap and a max heap over the same tagged entries, and a removal from one side marks the entry inactive so the other side skips it lazily. That is the classic way to add a second end to a priority queue you already have, which makes it the implementation to port when a DEPQ must be built on an existing heap library or across a language boundary. It costs one extra pointer per entry, holds stale entries until they surface, and gives amortized rather than worst-case O(log n) pops, because compaction is charged to the removals that produced the garbage. It is also the friendliest DEPQ to make concurrent: the two heaps can be guarded independently and the active flag is a single atomic word, whereas an interval or min-max heap needs a lock over the whole array. The trade-offs are memory and the subtle stale-entry bookkeeping — validate() exists to prove the two heaps agree — so choose a min-max heap, deap or interval heap when you want one array, O(1) peeks and no laziness.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "insert the same tagged entry into both heaps" },
      { operation: "popMin / popMax", bound: "O(log n) amortized", note: "stale roots are discarded as they surface; compaction is amortized" },
      { operation: "peekMin / peekMax", bound: "O(1) amortized", note: "stale roots at the top are discarded on the way" },
      { operation: "getMin / getMax", bound: "O(1) amortized" },
      { operation: "build", bound: "O(n)", note: "Floyd heapify of both heaps over the same entries" },
      { operation: "height", bound: "O(1)", note: "edges of a complete tree holding the live elements" },
      { operation: "toArray / iteration", bound: "O(n)", note: "walks the min heap and skips inactive entries" },
      { operation: "validate", bound: "O(n)", note: "both heap orders, the stale bound, and cross-heap bookkeeping" },
    ],
    caveats: [
      "Pops and peeks are amortized, not worst-case: stale entries are discarded only when they reach the top of their heap.",
      "Each heap may hold up to 2·size + 32 entries between compactions, so memory is O(n) but with a real constant.",
      "toArray() is the min heap's array order with inactive entries skipped — a filtered array, not necessarily heap-ordered, and never the max heap.",
      "Neither heap nor the cross-references are exposed publicly; only toArray(), validate() and the peeks can be observed.",
      "undefined is rejected, and the default comparator refuses null and plain objects; there is no merge()/meld.",
    ],
    tags: ["depq", "heap", "two-heap", "lazy deletion", "double-ended", "scheduling", "concurrent"],
  },

  factory: {
    create: () => {
      const queue = new TwoHeapDepq<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "TwoHeapDepq",
    label: "two-heap DEPQ",
    deserialize: (json) => TwoHeapDepq.deserialize(json),
  }),

  visualizer: {
    view: "Logical view (no heap access) + design sketch",
    note:
      "Honest logical view: TwoHeapDepq keeps both heaps and their cross-references private, and toArray() returns the live entries in min-heap array order with lazily deleted entries skipped. The strip below is that exposed order; the second strip is a sorted copy for display only. The diagram describes the documented two-heap design, not live data — use validate() to confirm the two heaps agree.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty two-heap DEPQ — push a value to fill both heaps");
        return;
      }
      const values = queue.toArray();
      const parts = vizParts(host, ["exposed", "sorted", "sketch"]);

      renderSequence(parts.exposed, cellsFromValues(values), {
        caption:
          "toArray() — live entries in the private min heap's array order, inactive (lazily deleted) entries skipped; index 0 is peekMin(), the other end is not sorted",
        maxCells: 40,
        pointers: [{ index: 0, label: "peekMin", tone: "good" }],
      });

      const sorted = [...values].sort((left, right) => queue.compare(left, right));
      const pointers: SequencePointer[] = [
        { index: 0, label: "min", tone: "good" },
        { index: sorted.length - 1, label: "max", tone: "hot" },
      ];
      renderSequence(parts.sorted, cellsFromValues(sorted), {
        caption: "the same contents sorted for display only — peekMax() reads the private max heap instead of this order",
        maxCells: 40,
        pointers,
      });

      renderText(parts.sketch, DESIGN_SKETCH, {
        caption: "documented two-heap design (not live data) — lazy deletion and compaction",
        tone: "muted",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => [
    { label: "height", value: String(queue.height), hint: "complete tree over the live element count" },
    { label: "peekMin()", value: show(queue.peekMin()), hint: "min heap root, stale roots discarded on the way" },
    { label: "peekMax()", value: show(queue.peekMax()), hint: "max heap root, stale roots discarded on the way" },
    { label: "exposed order", value: "min-heap array order, live only", hint: "toArray() filters inactive entries" },
    { label: "max heap", value: "private — not observable", hint: "no accessor is exposed; validate() proves the pairing" },
    {
      label: "stale-entry bound",
      value: "2 · size + 32 per heap",
      hint: "compaction is amortized O(1) per pop",
    },
  ],
});
