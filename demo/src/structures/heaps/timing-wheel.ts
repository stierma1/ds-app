/**
 * TimingWheel — Varghese & Lauck hierarchical timing wheel. Level 0 has `slots` buckets of one
 * tick each, level 1 has `slots` buckets of `slots` ticks each, and so on; an event is placed at
 * the coarsest level that still cascades it before it is due. The page shows the level geometry,
 * the level-0 ring and the pending table, because "which wheel holds the event" is the lesson.
 */
import { TimingWheel } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence, cellsFromValues } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import {
  numberParam,
  peekField,
  readInternal,
  renderSections,
  renderLeveledWheel,
  valueParam,
} from "./common.ts";

const SLOTS = 8;
const LEVELS = 3;
const TICK = 1;

/** Seed events: near ones stay at level 0, far ones are placed on coarser wheels. */
const SEED_EVENTS: ReadonlyArray<readonly [number, string]> = [
  [2, "retry"],
  [5, "flush"],
  [5, "metrics"],
  [9, "gc"],
  [20, "compact"],
  [31, "timeout"],
];

interface WheelEventLike {
  id: number;
  time: number;
  tick: number;
  seq: number;
  level: number;
  slot: number;
  value: unknown;
}

interface WheelLevelLike {
  slots: Array<WheelEventLike[]>;
}

function wheelLevels(wheel: TimingWheel<unknown>): WheelLevelLike[] | null {
  const levels = readInternal<WheelLevelLike[]>(wheel, "_wheel");
  return Array.isArray(levels) ? levels : null;
}

function pendingEvents(wheel: TimingWheel<unknown>): WheelEventLike[] | null {
  const byId = readInternal<Map<number, WheelEventLike>>(wheel, "_eventsById");
  if (!byId) return null;
  return [...byId.values()].sort((a, b) => a.time - b.time || a.seq - b.seq);
}

const timeParam = (name: string, description: string) =>
  numberParam(name, description, { integer: false, placeholder: "5" });

export const timingWheel = defineStructure<TimingWheel<unknown>>({
  meta: {
    id: "timing-wheel",
    name: "TimingWheel",
    module: "heaps",
    phase: 3,
    family: "Timer queue (hierarchical wheel)",
    summary:
      "Hierarchical timing wheel: level-0 slots of one tick, level-1 slots of slots ticks, and so on, so schedule and per-tick advance are O(1) amortized with O(levels) cascade work per tick.",
    useCases:
      "Use a timing wheel when the clock advances in discrete ticks and timers must be armed and cancelled at very high rates — network stacks, HTTP server timeouts, game loops, and rate limiters all fit. Each event is stored at the coarsest level whose slot will still cascade it before its deadline, so a tick only drains one level-0 slot and cascades the coarser buckets that turn over, giving O(1) amortized schedule and O(1) per tick instead of a heap's O(log n) per event. Extra levels are added on demand for far-future events, and a very large clock jump falls back to a single rebuild, so the structure degrades gracefully instead of iterating a million empty ticks. The trade against a calendar queue is granularity: the wheel quantizes events to tick boundaries (with tickSize > 1 an event can still be pending while now is past its nominal time), so it suits a fixed-tick simulation better than arbitrary real-valued event times. It also only fires on advance(), like every timer queue here; there is no background clock. Choose the calendar queue when event times are sparse and arbitrary, and the wheel when the clock is stepped in fixed increments.",
    complexity: [
      { operation: "schedule(time, value)", bound: "O(1) amortized", note: "place at the coarsest wheel that cascades in time; may add a level" },
      { operation: "cancel(id)", bound: "O(1)", note: "unlink; recomputing the earliest event costs O(levels · ⌈slots/32⌉)" },
      { operation: "advance(time)", bound: "O(ticks + cascades + k log k)", note: "k = due events; a >1M-tick jump rebuilds once" },
      { operation: "peekTime", bound: "O(1)", note: "cached earliest event" },
      { operation: "schedule with tickSize > 1", bound: "O(1)", note: "the event is quantized to the tick boundary at or after its time, so it can fire up to tickSize - 1 ticks late" },
      { operation: "toArray / iterate", bound: "O(n log n)", note: "active events in time order" },
      { operation: "merge", bound: "not supported" },
    ],
    caveats: [
      "Time only moves when you call advance(t); nothing fires in the background.",
      "With tickSize > 1 events are quantized: an event can still be pending while now is already past its time, until its tick boundary is reached.",
      "schedule(t) with t < now throws RangeError and advance(t) with t < now throws RangeError.",
      "levels grows on demand for far-future events; a jump of more than a million ticks switches to a single O(n log n) rebuild.",
      "cancel(id) returns false for an unknown or already-delivered id.",
      "There is no merge on this class.",
    ],
    tags: ["heap", "priority queue", "timer", "timing wheel", "hierarchical", "simulation"],
  },

  factory: {
    create: () => {
      const wheel = new TimingWheel<unknown>({ tickSize: TICK, slots: SLOTS, levels: LEVELS, now: 0 });
      for (const [time, label] of SEED_EVENTS) wheel.schedule(time, label);
      return wheel;
    },
    initialState: `Six events at ticks 2, 5, 5, 9, 20 and 31, with tickSize ${TICK}, ${SLOTS} slots per level and ${LEVELS} initial levels. Near events sit in level 0; tick 9, 20 and 31 land on level 1, whose slots are ${SLOTS} ticks wide.`,
  },

  methods: [
    {
      name: "schedule",
      signature: "schedule(time: number, value: T): number",
      doc: "Place an event at the coarsest wheel that still cascades it before its time; returns the id.",
      params: [
        timeParam("time", "Event time; must be finite and >= now."),
        valueParam,
      ],
      invoke: (wheel, args) => wheel.schedule(arg<number>(args, 0, "time"), arg(args, 1, "value")),
      resultKind: "number",
      mutates: true,
      note: "Watch the level column: far-future events go to coarser wheels, and a very far one adds a level.",
    },
    {
      name: "cancel",
      signature: "cancel(id: number): boolean",
      doc: "Remove a pending event by id; false when the id is unknown or already delivered.",
      params: [numberParam("id", "Event id returned by schedule().")],
      invoke: (wheel, args) => wheel.cancel(arg<number>(args, 0, "id")),
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(time: number): T[]",
      doc: "Step the clock forward tick by tick, cascading coarser wheels, and return due events in time order.",
      params: [timeParam("time", "New clock value; must be >= now.")],
      invoke: (wheel, args) => wheel.advance(arg<number>(args, 0, "time")),
      resultKind: "list",
      mutates: true,
      note: "This is the only way events fire — the wheel has no background clock.",
    },
    {
      name: "peekTime",
      signature: "peekTime(): number | undefined",
      doc: "Return the earliest pending event time without removing it.",
      invoke: (wheel) => wheel.peekTime(),
    },
    {
      name: "now",
      signature: "get now(): number",
      doc: "Return the current simulation time.",
      invoke: (wheel) => wheel.now,
      resultKind: "number",
    },
    {
      name: "levels",
      signature: "get levels(): number",
      doc: "Return the current number of wheel levels (grows for far-future events).",
      invoke: (wheel) => wheel.levels,
      resultKind: "number",
    },
    {
      name: "slots",
      signature: "get slots(): number",
      doc: "Return the number of slots per level (fixed at construction).",
      invoke: (wheel) => wheel.slots,
      resultKind: "number",
    },
    {
      name: "tickSize",
      signature: "get tickSize(): number",
      doc: "Return the time units per tick (fixed at construction); above 1 the wheel quantizes.",
      invoke: (wheel) => wheel.tickSize,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every event but keep now and the wheel geometry.",
      invoke: (wheel) => wheel.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when no events are pending.",
      invoke: (wheel) => wheel.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return the pending values in non-decreasing time order.",
      invoke: (wheel) => wheel.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return events, geometry and the id counter as a versioned JSON record.",
      invoke: (wheel) => wheel.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check placement, slot bookkeeping, ticks, ids, and the cached earliest event.",
      invoke: (wheel) => wheel.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in time order.",
      invoke: (wheel) => wheel[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the wheel mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, options?): TimingWheel<T>",
      doc: "Rebuild a wheel from a serialize() record, keeping the serialized geometry unless overridden.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"TimingWheel","version":1,"events":[],"now":0,"tickSize":1,"slots":8,"levels":3}',
          description: "Serialized TimingWheel record (string or already-parsed object).",
        },
        {
          name: "slots",
          type: "number",
          required: false,
          kind: "integer",
          default: "from payload",
          placeholder: "(optional)",
          description: "Override slots per level (2 … 1048576).",
        },
      ],
      invoke: (args) => {
        const slots = args[1] === undefined ? undefined : arg<number>(args, 1, "slots");
        return TimingWheel.deserialize(arg(args, 0, "json"), slots === undefined ? {} : { slots });
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Wheel levels + level-0 ring",
    note: "Level occupancy and event placement are read from the wheel's internal slot arrays through a guarded read-only cast (the class exposes no slot accessor), so the levels shown are the real placement. Fallback if unavailable: the time-ordered pending list only.",
    render(host, wheel) {
      const levels = wheelLevels(wheel);
      const pending = pendingEvents(wheel);
      const slots = wheel.slots;
      const tickSize = wheel.tickSize;
      const currentTick = Math.floor(wheel.now / tickSize);
      const activeSlot = ((currentTick % slots) + slots) % slots;
      const sections: VizSection[] = [];

      sections.push({
        title: "Level geometry",
        hint: "level k slots span slots^k ticks; events sit as coarse as possible without missing their tick",
        draw: (into) => {
          if (!levels) {
            renderSequence(into, cellsFromValues(wheel.toArray()), { maxCells: 48 });
            return;
          }
          const rows: GridValue[][] = levels.map((level, index) => {
            const occupied = level.slots.filter((slot) => slot.length > 0).length;
            const events = level.slots.reduce((sum, slot) => sum + slot.length, 0);
            return [
              index,
              slots,
              `${slots ** index * tickSize} ticks`,
              occupied,
              events,
            ];
          });
          renderGrid(into, rows, {
            headers: ["level", "slots", "span", "occupied", "events"],
            maxRows: 32,
            highlightRows: [0],
          });
        },
      });

      sections.push({
        title: "Concentric wheel (inner = level 0)",
        hint: `level 0 is the finest ring: tick ${currentTick} sits in slot ${activeSlot}; a filled segment holds events`,
        draw: (into) => {
          if (!levels) {
            renderSequence(into, cellsFromValues(wheel.toArray()), {
              maxCells: 48,
              emptyLabel: "wheel internals unavailable and no pending events",
            });
            return;
          }
          const rings = levels.map((level, index) => ({
            counts: level.slots.map((slot) => slot.length),
            activeSlot: Math.floor(currentTick / slots ** index) % slots,
          }));
          renderLeveledWheel(into, {
            slots,
            rings,
            center: [`now ${wheel.now}`, `tick ${currentTick}`, `pending ${wheel.size}`],
            legend: levels.map(
              (_, index) => `L${index} = ${slots ** index * tickSize} ticks/slot`,
            ),
          });
        },
      });

      sections.push({
        title: "Pending events (time order)",
        hint: "level/slot show which wheel holds each event",
        draw: (into) => {
          if (!pending) {
            renderSequence(into, cellsFromValues(wheel.toArray()), { maxCells: 48, emptyLabel: "no pending events" });
            return;
          }
          const rows: GridValue[][] = pending.map((event) => [
            event.id,
            event.time,
            event.tick,
            `L${event.level}/s${event.slot}`,
            labelOf(event.value),
          ]);
          renderGrid(into, rows, {
            headers: ["id", "time", "tick", "wheel", "value"],
            maxRows: 40,
            highlightRows: pending.length === 0 ? [] : [0],
          });
        },
      });

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (wheel) => {
    const currentTick = Math.floor(wheel.now / wheel.tickSize);
    return [
      { label: "now", value: String(wheel.now), hint: "only advance() moves the clock" },
      { label: "levels", value: String(wheel.levels), hint: "grows for far-future events" },
      { label: "slots", value: String(wheel.slots), hint: "per level" },
      { label: "tickSize", value: String(wheel.tickSize), hint: wheel.tickSize > 1 ? "quantized: events round up to a tick boundary" : "no quantization" },
      { label: "current tick", value: String(currentTick), hint: `slot ${((currentTick % wheel.slots) + wheel.slots) % wheel.slots}` },
      { label: "pending", value: String(wheel.size) },
      { label: "peekTime()", value: wheel.peekTime() === undefined ? "— (empty)" : String(wheel.peekTime()) },
      peekField("next value", wheel.toArray()[0]),
    ];
  },
});
