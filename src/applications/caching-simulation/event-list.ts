import {
  assertDefined,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import {
  BinaryHeap,
  CalendarQueue,
  TimingWheel,
} from "../../heaps/index.ts";
import type { CalendarQueueOptions, TimerQueue, TimingWheelOptions } from "../../heaps/index.ts";
import type {
  EventListKind,
  HeapTimerQueueOptions,
  TimerQueueGeometryOptions,
} from "./types.ts";

interface HeapEvent<T> {
  id: number;
  time: number;
  seq: number;
  value: T;
  cancelled: boolean;
}

function compareHeapEvents<T>(left: HeapEvent<T>, right: HeapEvent<T>): number {
  return left.time - right.time || left.seq - right.seq;
}

function requireFiniteTime(time: unknown, name = "time"): number {
  if (typeof time !== "number" || !Number.isFinite(time)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return time;
}

function requireNonNegativeTime(time: unknown, name = "now"): number {
  if (typeof time !== "number" || !Number.isFinite(time) || time < 0) {
    throw new RangeError(`${name} must be a non-negative finite number`);
  }
  return time;
}

/**
 * The Part 6 `BinaryHeap` event list, wrapped in the shared `TimerQueue` contract. `schedule` is
 * O(log n), `advance` is O(k log n) for k due events, and `cancel` is O(1) expected via a Part 8
 * `HashMap` of live events plus a lazy cancelled flag; cancelled events are skipped when they
 * reach the heap top. Ties are delivered in scheduling order.
 */
export class HeapTimerQueue<T> extends ContainerBase<T> implements TimerQueue<T> {
  private _heap: BinaryHeap<HeapEvent<T>>;
  private readonly _events: HashMap<number, HeapEvent<T>>;
  private _now: number;
  private _nextId = 1;
  private _seq = 0;

  constructor(options: HeapTimerQueueOptions = {}) {
    super();
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("HeapTimerQueue options must be an object");
    }
    this._now = requireNonNegativeTime(options.now ?? 0);
    this._heap = new BinaryHeap<HeapEvent<T>>(compareHeapEvents);
    this._events = new HashMap<number, HeapEvent<T>>();
  }

  /** O(1): current simulation time. */
  get now(): number {
    return this._now;
  }

  /** O(log n): inserts an event into the binary heap. */
  schedule(time: number, value: T): number {
    requireFiniteTime(time);
    assertDefined(value);
    if (time < this._now) {
      throw new RangeError("cannot schedule an event before now");
    }
    const event: HeapEvent<T> = {
      id: this._nextId++,
      time,
      seq: this._seq++,
      value,
      cancelled: false,
    };
    this._events.set(event.id, event);
    this._heap.push(event);
    this._size++;
    this.touch();
    return event.id;
  }

  /** O(1) expected plus a lazy O(log n) top cleanup. */
  cancel(id: number): boolean {
    assertInteger(id, "id");
    const event = this._events.get(id);
    if (event === undefined) {
      return false;
    }
    event.cancelled = true;
    this._events.delete(id);
    this._size--;
    this.cleanTop();
    this.touch();
    return true;
  }

  /** O((cancelled + k) log n): removes cancelled heads and returns events due by `time`. */
  advance(time: number): T[] {
    requireFiniteTime(time);
    if (time < this._now) {
      throw new RangeError("cannot advance backwards");
    }
    const values: T[] = [];
    while (true) {
      this.cleanTop();
      const top = this._heap.peek();
      if (top === undefined || top.time > time) {
        break;
      }
      this._heap.pop();
      if (top.cancelled || this._events.get(top.id) !== top) {
        continue;
      }
      this._events.delete(top.id);
      this._size--;
      values.push(top.value);
    }
    this._now = time;
    this.touch();
    return values;
  }

  /** O(1) amortized: earliest scheduled time after skipping cancelled heads. */
  peekTime(): number | undefined {
    this.cleanTop();
    return this._heap.peek()?.time;
  }

  /** O(n): active events in non-decreasing (time, scheduling order). */
  override toArray(): T[] {
    return this.sortedEvents().map((event) => event.value);
  }

  /** O(n log n) up front: snapshot iterator in time order. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n + capacity) expected: drops every event; `now` is retained. */
  override clear(): void {
    this._heap = new BinaryHeap<HeapEvent<T>>(compareHeapEvents);
    this._events.clear();
    this._size = 0;
    this.touch();
  }

  /** O(n + capacity) expected: checks the heap, live map, times, ids, and tie ordering. */
  override validate(): true | string {
    if (!(this._now >= 0 && Number.isFinite(this._now))) {
      return "now must be a non-negative finite number";
    }
    if (this._events.size !== this._size) {
      return `live event map size ${this._events.size} does not match size ${this._size}`;
    }
    const heapStatus = this._heap.validate();
    if (heapStatus !== true) {
      return `heap: ${heapStatus}`;
    }
    const mapStatus = this._events.validate();
    if (mapStatus !== true) {
      return `event map: ${mapStatus}`;
    }
    const heapItems = this._heap.toArray();
    const inHeap = new Set<HeapEvent<T>>();
    for (const event of heapItems) {
      if (event === null || typeof event !== "object") {
        return "heap contains a non-event value";
      }
      if (!inHeap.add(event)) {
        return "same event object appears twice in the heap";
      }
      if (event.cancelled) {
        if (this._events.get(event.id) === event) {
          return "cancelled event is still live in the event map";
        }
      } else {
        if (this._events.get(event.id) !== event) {
          return "active heap event is missing from the event map";
        }
        if (event.value === undefined) {
          return "active heap event has an undefined value";
        }
        if (event.time < this._now) {
          return "active event is before now";
        }
        if (event.id >= this._nextId) {
          return "event id is not below the next id";
        }
      }
    }
    for (const event of this._events.values()) {
      if (event.cancelled || !inHeap.has(event)) {
        return "live event is missing from the heap or marked cancelled";
      }
    }
    return true;
  }

  /** O(n log n): serializes active events in time order with `now`, id, and sequence counters. */
  override serialize(): string {
    return serializeRecord("HeapTimerQueue", {
      now: this._now,
      nextId: this._nextId,
      nextSeq: this._seq,
      events: this.sortedEvents().map((event) => ({
        id: event.id,
        time: event.time,
        seq: event.seq,
        value: event.value,
      })),
    });
  }

  /** O(n log n): restores active events, `now`, and counters. */
  static deserialize<T>(
    json: unknown,
    options: HeapTimerQueueOptions = {},
  ): HeapTimerQueue<T> {
    const payload = parseSerialized(json, "HeapTimerQueue");
    const now = options.now ?? readNumber(payload, "now");
    const queue = new HeapTimerQueue<T>({ now });
    const events = readArray(payload, "events");
    const seenIds = new Set<number>();
    let maxId = 0;
    let maxSeq = -1;
    for (let index = 0; index < events.length; index++) {
      const raw = readObject(events[index], `events[${index}]`);
      const id = readNumber(raw, "id");
      const time = readNumber(raw, "time");
      const seq = readNumber(raw, "seq");
      const value = readValue<T>(raw.value, `events[${index}].value`);
      if (!Number.isInteger(id) || id < 1) {
        throw new TypeError(`events[${index}].id must be a positive integer`);
      }
      if (!Number.isInteger(seq) || seq < 0) {
        throw new TypeError(`events[${index}].seq must be a non-negative integer`);
      }
      if (seenIds.has(id)) {
        throw new TypeError(`duplicate event id ${id}`);
      }
      if (time < now) {
        throw new TypeError("serialized event is before now");
      }
      seenIds.add(id);
      maxId = Math.max(maxId, id);
      maxSeq = Math.max(maxSeq, seq);
      const event: HeapEvent<T> = {
        id,
        time,
        seq,
        value,
        cancelled: false,
      };
      queue._events.set(id, event);
      queue._heap.push(event);
      queue._size++;
    }
    const nextId = payload.nextId === undefined
      ? maxId + 1
      : readNumber(payload, "nextId");
    if (!Number.isInteger(nextId) || nextId <= maxId) {
      throw new TypeError("nextId must be an integer greater than every event id");
    }
    const nextSeq = payload.nextSeq === undefined
      ? maxSeq + 1
      : readNumber(payload, "nextSeq");
    if (!Number.isInteger(nextSeq) || nextSeq < maxSeq + 1) {
      throw new TypeError("nextSeq must be an integer greater than every event sequence");
    }
    queue._nextId = nextId;
    queue._seq = nextSeq;
    const status = queue.validate();
    if (status !== true) {
      throw new TypeError(`Invalid HeapTimerQueue payload: ${status}`);
    }
    return queue;
  }

  private cleanTop(): void {
    while (true) {
      const top = this._heap.peek();
      if (top === undefined) {
        return;
      }
      if (!top.cancelled && this._events.get(top.id) === top) {
        return;
      }
      this._heap.pop();
    }
  }

  private sortedEvents(): Array<HeapEvent<T>> {
    return [...this._events.values()].sort(compareHeapEvents);
  }
}

export { HeapTimerQueue as BinaryHeapTimerQueue, HeapTimerQueue as BinaryHeapEventQueue };

/** O(1): normalizes event-list names and aliases to one of the three implementations. */
export function normalizeEventListKind(kind: unknown): EventListKind {
  if (kind === undefined) {
    return "calendar-queue";
  }
  if (typeof kind !== "string") {
    throw new TypeError("eventList must be a string");
  }
  const normalized = kind.trim().toLowerCase().replace(/[_\s]+/g, "-");
  switch (normalized) {
    case "calendar-queue":
    case "calendar":
    case "calendarqueue":
      return "calendar-queue";
    case "timing-wheel":
    case "wheel":
    case "timingwheel":
      return "timing-wheel";
    case "binary-heap":
    case "heap":
    case "binaryheap":
    case "binary-heap-queue":
      return "binary-heap";
    default:
      throw new RangeError(`unknown event list ${kind}`);
  }
}

function readGeometryOptions(
  options: TimerQueueGeometryOptions | undefined,
): TimerQueueGeometryOptions {
  if (options === undefined) {
    return {};
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("eventListOptions must be an object");
  }
  return options;
}

/** O(1): constructs the selected Part 6 timer queue implementation. */
export function createTimerQueue<T = unknown>(
  kind: EventListKind | string | undefined,
  options: TimerQueueGeometryOptions = {},
): TimerQueue<T> {
  const resolved = normalizeEventListKind(kind);
  const geometry = readGeometryOptions(options);
  switch (resolved) {
    case "calendar-queue": {
      const calendarOptions: CalendarQueueOptions = {
        bucketCount: geometry.bucketCount,
        bucketWidth: geometry.bucketWidth,
        now: geometry.now,
      };
      return new CalendarQueue<T>(calendarOptions);
    }
    case "timing-wheel": {
      const wheelOptions: TimingWheelOptions = {
        tickSize: geometry.tickSize,
        slots: geometry.slots,
        levels: geometry.levels,
        now: geometry.now,
      };
      return new TimingWheel<T>(wheelOptions);
    }
    case "binary-heap":
      return new HeapTimerQueue<T>({ now: geometry.now });
  }
}

export const createEventList = createTimerQueue;
