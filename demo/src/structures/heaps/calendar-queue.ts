/**
 * CalendarQueue — Brown's calendar queue: events live in "day" buckets arranged as a ring of
 * `bucketCount` slots, and the structure resizes its geometry from the observed event spacing.
 * The page shows the ring, the current day → bucket mapping, and the pending event table.
 */
import { CalendarQueue } from "@ds/heaps/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence, cellsFromValues } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import {
  numberParam,
  peekField,
  readInternal,
  renderSections,
  renderWheel,
  valueParam,
} from "./common.ts";

const BUCKETS = 8;
const WIDTH = 1;

/** Seed events: (time, label). Two events share time 3 to show scheduling-order tie breaking. */
const SEED_EVENTS: ReadonlyArray<readonly [number, string]> = [
  [2, "retry"],
  [3, "flush"],
  [3, "metrics"],
  [5, "gc"],
  [8, "compact"],
  [12, "timeout"],
];

interface EventLike {
  id: number;
  time: number;
  seq: number;
  value: unknown;
}

function eventBuckets(queue: CalendarQueue<unknown>): EventLike[][] | null {
  const buckets = readInternal<EventLike[][]>(queue, "_buckets");
  return Array.isArray(buckets) ? buckets : null;
}

function pendingEvents(queue: CalendarQueue<unknown>): EventLike[] | null {
  const byId = readInternal<Map<number, EventLike>>(queue, "_eventsById");
  if (!byId) return null;
  return [...byId.values()].sort((a, b) => a.time - b.time || a.seq - b.seq);
}

const timeParam = (name: string, description: string) =>
  numberParam(name, description, { integer: false, placeholder: "3" });

export const calendarQueue = defineStructure<CalendarQueue<unknown>>({
  meta: {
    id: "calendar-queue",
    name: "CalendarQueue",
    module: "heaps",
    phase: 3,
    family: "Timer queue (calendar / Brown)",
    summary:
      "Brown's calendar queue for timed events: an event at time t lives in day floor(t / bucketWidth) stored in bucket day mod bucketCount, giving O(1) amortized schedule, cancel and next-event, with geometry re-estimated as events arrive.",
    useCases:
      "Reach for a calendar queue when the workload is timers: schedule an event at a future time, cancel it by id, and advance the clock to fire everything that is due. A binary heap of (time, event) works but pays O(log n) for every schedule and cancel; the calendar queue spreads events over a ring of day buckets sized so each bucket holds O(1) entries, which makes schedule, cancel and each delivered event O(1) amortized under a stable event-time distribution. The subtle part — and the reason this implementation resizes — is that the right bucket width depends on how densely events cluster in time, so Brown's algorithm doubles or halves the ring and recomputes the width from the observed separations of the earliest events. It is the classic structure behind discrete-event simulators and network timer wheels, and it handles far-future events by giving them their own empty days rather than stretching the near buckets. The alternative is a hierarchical timing wheel, which is O(1) per tick and better when the clock advances in fixed steps; the calendar queue is better when events arrive with arbitrary times and the queue is mostly idle. Note that time only moves when you call advance() — there is no background clock.",
    complexity: [
      { operation: "schedule(time, value)", bound: "O(1) amortized", note: "sorted insert into one day bucket; occasional resize" },
      { operation: "cancel(id)", bound: "O(1) amortized", note: "unlink from its bucket by id" },
      { operation: "advance(time)", bound: "O(1) amortized per delivered event", note: "O(n) worst case for a direct next-event search" },
      { operation: "peekTime", bound: "O(1)", note: "earliest event is tracked" },
      { operation: "resize", bound: "O(n) amortized", note: "re-buckets every event; Θ(bucketCount) operations between resizes" },
      { operation: "toArray / iterate", bound: "O(n log n)", note: "active events in time order" },
      { operation: "merge", bound: "not supported" },
    ],
    caveats: [
      "Time only moves when you call advance(t): nothing fires in the background, and the pending table is what will fire next.",
      "schedule(t) with t < now throws RangeError, and advance(t) with t < now throws RangeError — the clock is monotone.",
      "Event ids are numbers issued by schedule(); cancel(id) returns false for an unknown or already-fired id.",
      "bucketCount and bucketWidth are live values: the queue resizes as events arrive, so the ring you see can change between renders.",
      "Ties are delivered in scheduling order, not by value.",
      "There is no merge on this class.",
    ],
    tags: ["heap", "priority queue", "timer", "calendar queue", "simulation", "brown"],
  },

  factory: {
    create: () => {
      const queue = new CalendarQueue<unknown>({ bucketCount: BUCKETS, bucketWidth: WIDTH, now: 0 });
      for (const [time, label] of SEED_EVENTS) queue.schedule(time, label);
      return queue;
    },
    initialState: `Six events scheduled at times 2, 3, 3, 5, 8 and 12 with now = 0, bucketCount ${BUCKETS}, bucketWidth ${WIDTH}. Day d = floor(t / ${WIDTH}) lands in bucket d mod ${BUCKETS}.`,
  },

  methods: [
    {
      name: "schedule",
      signature: "schedule(time: number, value: T): number",
      doc: "Insert an event at a future time and return the cancellation id.",
      params: [
        timeParam("time", "Event time; must be finite and >= now."),
        valueParam,
      ],
      invoke: (queue, args) => queue.schedule(arg<number>(args, 0, "time"), arg(args, 1, "value")),
      resultKind: "number",
      mutates: true,
      note: "Returns the event id; keep it for cancel().",
    },
    {
      name: "cancel",
      signature: "cancel(id: number): boolean",
      doc: "Remove a pending event by id; false when the id is unknown or already fired.",
      params: [numberParam("id", "Event id returned by schedule().")],
      invoke: (queue, args) => queue.cancel(arg<number>(args, 0, "id")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(time: number): T[]",
      doc: "Set now to a later time and return every event with time <= it, in time order.",
      params: [timeParam("time", "New clock value; must be >= now.")],
      invoke: (queue, args) => queue.advance(arg<number>(args, 0, "time")),
      resultKind: "list",
      mutates: true,
      note: "This is the only way events fire — the queue has no background clock.",
    },
    {
      name: "peekTime",
      signature: "peekTime(): number | undefined",
      doc: "Return the earliest pending event time without removing it.",
      invoke: (queue) => queue.peekTime(),
    },
    {
      name: "now",
      signature: "get now(): number",
      doc: "Return the current simulation time (advanced only by advance()).",
      invoke: (queue) => queue.now,
      resultKind: "number",
    },
    {
      name: "bucketCount",
      signature: "get bucketCount(): number",
      doc: "Return the current ring size (grows and shrinks with the event count).",
      invoke: (queue) => queue.bucketCount,
      resultKind: "number",
    },
    {
      name: "bucketWidth",
      signature: "get bucketWidth(): number",
      doc: "Return the current bucket width in time units (re-estimated on every resize).",
      invoke: (queue) => queue.bucketWidth,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every event but keep now and the geometry.",
      invoke: (queue) => queue.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when no events are pending.",
      invoke: (queue) => queue.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return the pending values in non-decreasing time order.",
      invoke: (queue) => queue.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return events, geometry and the id counter as a versioned JSON record.",
      invoke: (queue) => queue.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check geometry, bucket placement and order, ids, counts, and the tracked minimum.",
      invoke: (queue) => queue.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in time order.",
      invoke: (queue) => queue[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the queue mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, options?): CalendarQueue<T>",
      doc: "Rebuild a queue from a serialize() record, keeping the serialized geometry unless overridden.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"CalendarQueue","version":1,"events":[],"now":0,"bucketCount":8,"bucketWidth":1}',
          description: "Serialized CalendarQueue record (string or already-parsed object).",
        },
        {
          name: "bucketCount",
          type: "number",
          required: false,
          kind: "integer",
          default: "from payload",
          placeholder: "(optional)",
          description: "Override the ring size (1 … 1048576).",
        },
      ],
      invoke: (args) => {
        const bucketCount = optArg<number>(args, 1);
        return CalendarQueue.deserialize(arg(args, 0, "json"), bucketCount === undefined ? {} : { bucketCount });
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Calendar ring + pending events",
    note: "The ring, the event table and the day mapping come from the queue's bucket array through a guarded read-only cast (the class exposes no bucket accessor) — they are the real storage. Fallback if unavailable: the time-ordered pending list only.",
    render(host, queue) {
      const buckets = eventBuckets(queue);
      const pending = pendingEvents(queue);
      const width = queue.bucketWidth;
      const count = queue.bucketCount;
      const day = width > 0 ? Math.floor(queue.now / width) : 0;
      const active = ((day % count) + count) % count;
      const counts = buckets ? buckets.map((bucket) => bucket.length) : [];

      renderSections(host, [
        {
          title: "Calendar ring",
          hint: `now ${queue.now} → day ${day} → bucket ${day} mod ${count} = ${active}`,
          draw: (into) => {
            if (!buckets) {
              renderSequence(into, cellsFromValues(queue.toArray()), {
                maxCells: 48,
                emptyLabel: "bucket internals unavailable and no pending events",
              });
              return;
            }
            renderWheel(into, {
              slots: count,
              activeSlot: active,
              counts,
              labelOfSlot: (slot) => `b${slot}`,
              captionOfSlot: (slot) => {
                // The next day with this residue class, i.e. the next time this bucket is used.
                const days = Math.ceil((day - slot) / count) * count + slot;
                return Number.isFinite(days) ? `day ${days}` : undefined;
              },
              center: [`now ${queue.now}`, `day ${day} → b${active}`, `bucketWidth ${width}`, `pending ${queue.size}`],
            });
          },
        },
        {
          title: "Pending events (time order)",
          hint: "id · time · value — ids are what cancel() takes",
          draw: (into) => {
            if (!pending) {
              renderSequence(into, cellsFromValues(queue.toArray()), { maxCells: 48, emptyLabel: "no pending events" });
              return;
            }
            const rows: GridValue[][] = pending.map((event) => [
              event.id,
              event.time,
              labelOf(event.value),
              Math.floor(event.time / width) % count,
            ]);
            renderGrid(into, rows, {
              headers: ["id", "time", "value", "bucket"],
              maxRows: 40,
              highlightRows: pending.length === 0 ? [] : [0],
            });
          },
        },
        {
          title: "Bucket contents",
          hint: "day d = floor(time / bucketWidth); bucket = d mod bucketCount",
          draw: (into) => {
            if (!buckets) {
              renderSequence(into, cellsFromValues(queue.toArray()), { maxCells: 48 });
              return;
            }
            const rows: GridValue[][] = buckets.map((bucket, index) => [
              index,
              bucket.length,
              bucket.length === 0
                ? "—"
                : bucket
                    .map((event) => `${event.id}:${labelOf(event.value)}@${event.time}`)
                    .slice(0, 10)
                    .join(", ") + (bucket.length > 10 ? ", …" : ""),
            ]);
            renderGrid(into, rows, { headers: ["bucket", "events", "id:value@time"], maxRows: 64, highlightRows: [active] });
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const width = queue.bucketWidth;
    const count = queue.bucketCount;
    const day = width > 0 ? Math.floor(queue.now / width) : 0;
    return [
      { label: "now", value: String(queue.now), hint: "only advance() moves the clock" },
      { label: "bucketCount", value: String(count), hint: "ring size; resizes with the event count" },
      { label: "bucketWidth", value: String(width), hint: "time units per day" },
      { label: "current bucket", value: `${((day % count) + count) % count}`, hint: `day ${day} mod ${count}` },
      { label: "pending", value: String(queue.size) },
      {
        label: "peekTime()",
        value: queue.peekTime() === undefined ? "— (empty)" : String(queue.peekTime()),
        hint: "earliest scheduled time",
      },
      peekField("next value", queue.toArray()[0]),
    ];
  },
});
