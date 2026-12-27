import { assertInteger, resolveRandomSource } from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import { ArrayDeque } from "../../lists/index.ts";
import { TimingWheel } from "../../heaps/index.ts";
import type { TimerQueue } from "../../heaps/index.ts";
import {
  createTimerQueue,
  normalizeEventListKind,
} from "./event-list.ts";
import { SampleStat, TimeWeightedStat } from "./stats.ts";
import type {
  EventListKind,
  ScheduledEvent,
  SimulationHandler,
  SimulationOptions,
  SimulationProcessFactory,
  SimulationProcessGenerator,
  SimulationProcessHandle,
  SimulationRunOptions,
  SimulationStatSnapshot,
  SimulationWait,
  SimulationWaitUntil,
  TimerQueueGeometryOptions,
} from "./types.ts";

interface SimEvent {
  id: number;
  time: number;
  callback: SimulationHandler;
  canceled: boolean;
}

interface EventRecord {
  timerId: number;
  event: SimEvent;
}

interface PendingEvent {
  event: SimEvent;
  deliveryTime: number;
}

interface ProcessRecord {
  id: number;
  iterator: SimulationProcessGenerator;
  wakeupId: number | null;
  done: boolean;
  error: unknown;
  handle: SimulationProcessHandle;
}

function requireFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function requireNonNegative(value: unknown, name: string): number {
  const time = requireFinite(value, name);
  if (time < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return time;
}

function readObjectOptions<T extends object>(
  options: T | undefined,
  name: string,
): T {
  if (options === undefined) {
    return {} as T;
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError(`${name} must be an object`);
  }
  return options;
}

/**
 * Discrete-event simulation kernel over a Part 6 `TimerQueue` (`CalendarQueue` by default,
 * `TimingWheel` or the `BinaryHeap` reference), a Part 1 `ArrayDeque` for same-time pending events,
 * and the Part 12 seeded PRNG. Handlers schedule further events; generator processes can yield
 * delays or absolute waits. Statistics are time-weighted accumulators (`sim.stat`) or per-event
 * samples (`sim.sample`).
 */
export class Simulation {
  /** Normalized event-list implementation name. */
  readonly eventList: EventListKind;
  /** Seeded PRNG used by models and helper samplers. */
  readonly rng: ReturnType<typeof resolveRandomSource>;
  private readonly _startTime: number;
  private readonly _queue: TimerQueue<SimEvent>;
  private readonly _events: HashMap<number, EventRecord>;
  private readonly _pending: ArrayDeque<PendingEvent>;
  private readonly _stats = new Map<string, TimeWeightedStat | SampleStat>();
  private readonly _processes = new Map<number, ProcessRecord>();
  private _nextEventId = 1;
  private _nextProcessId = 1;
  private _now: number;
  private _processed = 0;

  constructor(options: SimulationOptions = {}) {
    const raw = readObjectOptions(options, "Simulation options");
    let geometry: TimerQueueGeometryOptions = {};
    if (raw.eventListOptions !== undefined) {
      geometry = readObjectOptions(
        raw.eventListOptions,
        "Simulation eventListOptions",
      );
    }
    const start = raw.startTime ?? geometry.now ?? 0;
    this._startTime = requireNonNegative(start, "startTime");
    this._now = this._startTime;
    this.eventList = normalizeEventListKind(raw.eventList);
    this._queue = createTimerQueue<SimEvent>(this.eventList, {
      ...geometry,
      now: this._startTime,
    });
    this._events = new HashMap<number, EventRecord>();
    this._pending = new ArrayDeque<PendingEvent>();
    this.rng = resolveRandomSource(raw.rng ?? raw.seed);
  }

  /** O(1): current simulation clock. */
  get now(): number {
    return this._now;
  }

  /** O(1): alias for {@link now}. */
  get time(): number {
    return this._now;
  }

  /** O(1): number of scheduled events that have not run or been cancelled. */
  get size(): number {
    return this._events.size;
  }

  /** O(1): true when no events are scheduled. */
  isEmpty(): boolean {
    return this._events.size === 0;
  }

  /** O(1): total events processed by `step`/`run`. */
  get processedEvents(): number {
    return this._processed;
  }

  /** O(1): underlying Part 6 timer queue. */
  get timerQueue(): TimerQueue<unknown> {
    return this._queue;
  }

  /** O(1): alias for {@link timerQueue}. */
  get queue(): TimerQueue<unknown> {
    return this._queue;
  }

  /** O(1): scheduled handle for a future event. */
  schedule(time: number, handler: SimulationHandler): number {
    const at = requireFinite(time, "time");
    if (at < this._now) {
      throw new RangeError("cannot schedule an event before now");
    }
    if (typeof handler !== "function") {
      throw new TypeError("event handler must be a function");
    }
    const event: SimEvent = {
      id: this._nextEventId++,
      time: at,
      callback: handler,
      canceled: false,
    };
    const timerId = this._queue.schedule(at, event);
    this._events.set(event.id, { timerId, event });
    return event.id;
  }

  /** O(1) plus `schedule`: schedules at `now + delay`. */
  after(delay: number, handler: SimulationHandler): number {
    const offset = requireNonNegative(delay, "delay");
    return this.schedule(this._now + offset, handler);
  }

  /** Alias for {@link schedule}. */
  at(time: number, handler: SimulationHandler): number {
    return this.schedule(time, handler);
  }

  /** Alias for {@link after}. */
  delay(delay: number, handler: SimulationHandler): number {
    return this.after(delay, handler);
  }

  /** Alias for {@link schedule}. */
  scheduleAt(time: number, handler: SimulationHandler): number {
    return this.schedule(time, handler);
  }

  /** Alias for {@link after}. */
  scheduleAfter(delay: number, handler: SimulationHandler): number {
    return this.after(delay, handler);
  }

  /** O(1) expected: cancels a scheduled event, including one already extracted at the current time. */
  cancel(id: number): boolean {
    assertInteger(id, "id");
    const record = this._events.get(id);
    if (record === undefined) {
      return false;
    }
    record.event.canceled = true;
    this._events.delete(id);
    this._queue.cancel(record.timerId);
    return true;
  }

  /** O(1): earliest pending event time without consuming it. */
  peekTime(): number | undefined {
    return this.nextTime();
  }

  /** O(1) snapshot of scheduled event handles in time order, without handlers. */
  toArray(): ScheduledEvent[] {
    const result: ScheduledEvent[] = [];
    for (const record of this._events.values()) {
      if (!record.event.canceled) {
        result.push({ id: record.event.id, time: record.event.time });
      }
    }
    result.sort((left, right) => left.time - right.time || left.id - right.id);
    return result;
  }

  /**
   * Processes one event: extracts the earliest due event, advances the clock, and invokes its
   * handler. Returns false when the event list is empty.
   */
  step(): boolean {
    while (true) {
      let front = this.nextPending();
      if (front === undefined) {
        if (!this.fillPending()) {
          return false;
        }
        front = this.nextPending();
        if (front === undefined) {
          return false;
        }
      }
      this._pending.popFront();
      const { event, deliveryTime } = front;
      if (
        event.canceled ||
        this._events.get(event.id)?.event !== event
      ) {
        continue;
      }
      this._events.delete(event.id);
      if (deliveryTime > this._now) {
        this._now = deliveryTime;
      }
      this._processed++;
      event.callback(this);
      return true;
    }
  }

  /**
   * Runs the event loop until the next event is later than `until`, no events remain, or
   * `maxEvents` events have run. When stopped by the horizon, the clock advances to `until` so
   * time-weighted statistics include the idle tail.
   */
  run(options: SimulationRunOptions = {}): number {
    const raw = readObjectOptions(options, "Simulation run options");
    let until: number | undefined;
    if (raw.until !== undefined) {
      until = requireFinite(raw.until, "until");
      if (until < this._now) {
        throw new RangeError("until cannot be before the current time");
      }
    }
    let maxEvents: number | undefined;
    if (raw.maxEvents !== undefined) {
      maxEvents = raw.maxEvents;
      if (
        typeof maxEvents !== "number" ||
        !Number.isInteger(maxEvents) ||
        maxEvents < 0
      ) {
        throw new TypeError("maxEvents must be a non-negative integer");
      }
    }
    let count = 0;
    while (maxEvents === undefined || count < maxEvents) {
      const next = this.nextTime();
      if (next === undefined) {
        break;
      }
      if (until !== undefined && next > until) {
        break;
      }
      if (!this.step()) {
        break;
      }
      count++;
    }
    const reachedLimit = maxEvents !== undefined && count >= maxEvents;
    if (until !== undefined && !reachedLimit && until > this._now) {
      this._now = until;
    }
    return count;
  }

  /** Alias for `run({ until })`. */
  runUntil(time: number): number {
    return this.run({ until: time });
  }

  /** O(1): gets or creates a time-weighted statistic bound to this simulation's clock. */
  stat(name: string, initial = 0): TimeWeightedStat {
    if (typeof name !== "string" || name.length === 0) {
      throw new TypeError("stat name must be a non-empty string");
    }
    const existing = this._stats.get(name);
    if (existing !== undefined) {
      if (!(existing instanceof TimeWeightedStat)) {
        throw new TypeError(`stat ${name} is a sample statistic`);
      }
      return existing;
    }
    const stat = new TimeWeightedStat({
      name,
      initial,
      startTime: this._now,
      clock: () => this._now,
    });
    this._stats.set(name, stat);
    return stat;
  }

  /** O(1): gets or creates a sample statistic. */
  sampleStat(name: string): SampleStat {
    if (typeof name !== "string" || name.length === 0) {
      throw new TypeError("sample name must be a non-empty string");
    }
    const existing = this._stats.get(name);
    if (existing !== undefined) {
      if (!(existing instanceof SampleStat)) {
        throw new TypeError(`stat ${name} is a time-weighted statistic`);
      }
      return existing;
    }
    const stat = new SampleStat(name);
    this._stats.set(name, stat);
    return stat;
  }

  /** O(1): records one sample in a named sample statistic. */
  sample(name: string, value: number): number {
    const stat = this.sampleStat(name);
    stat.record(value);
    return value;
  }

  /** O(1): snapshot of one named statistic, or all statistics when `name` is omitted. */
  stats(name: string): SimulationStatSnapshot;
  stats(): Record<string, SimulationStatSnapshot>;
  stats(
    name?: string,
  ): SimulationStatSnapshot | Record<string, SimulationStatSnapshot> {
    if (name !== undefined) {
      const existing = this._stats.get(name);
      if (existing === undefined) {
        return this.stat(name).snapshot();
      }
      return existing.snapshot();
    }
    const result: Record<string, SimulationStatSnapshot> = {};
    for (const [key, stat] of this._stats) {
      result[key] = stat.snapshot();
    }
    return result;
  }

  /** O(S): names of registered statistics in creation order. */
  statNames(): string[] {
    return [...this._stats.keys()];
  }

  /** O(1): uniform draw from `[0, 1)`. */
  random(): number {
    return this.rng.next();
  }

  /** O(1): uniform draw in `[min, max)`, or `[max, min)` when bounds are reversed. */
  uniform(min = 0, max = 1): number {
    const low = requireFinite(min, "min");
    const high = requireFinite(max, "max");
    if (low === high) {
      return low;
    }
    const [from, to] = low < high ? [low, high] : [high, low];
    return from + this.rng.next() * (to - from);
  }

  /** O(1): exponential draw with the given mean, by inverse transform from the seeded PRNG. */
  exponential(mean = 1): number {
    const scale = requireFinite(mean, "mean");
    if (scale <= 0) {
      throw new RangeError("mean must be positive");
    }
    return -scale * Math.log(1 - this.rng.next());
  }

  /** O(1): creates a relative wait token for a generator process. */
  wait(delay: number): SimulationWait {
    return { type: "wait", delay: requireNonNegative(delay, "delay") };
  }

  /** Alias for {@link wait}. */
  sleep(delay: number): SimulationWait {
    return this.wait(delay);
  }

  /** O(1): creates an absolute wait token for a generator process. */
  waitUntil(time: number): SimulationWaitUntil {
    const at = requireFinite(time, "time");
    if (at < this._now) {
      throw new RangeError("cannot wait until a time before now");
    }
    return { type: "waitUntil", time: at };
  }

  /**
   * Starts a generator process. The generator runs synchronously to its first yield; a yielded
   * number or `sim.wait(delay)` schedules a resume after that delay, and `sim.waitUntil(time)`
   * resumes at an absolute time. The value of the yield expression is the simulation clock at
   * resume. Errors are captured on `handle.error` and mark the process done.
   */
  spawn(
    process: SimulationProcessFactory | SimulationProcessGenerator,
  ): SimulationProcessHandle {
    let iterator: SimulationProcessGenerator;
    if (typeof process === "function") {
      iterator = process(this);
    } else {
      iterator = process;
    }
    if (
      iterator === null ||
      typeof iterator !== "object" ||
      typeof iterator.next !== "function"
    ) {
      throw new TypeError("process must be a generator or a generator factory");
    }
    const id = this._nextProcessId++;
    const record: ProcessRecord = {
      id,
      iterator,
      wakeupId: null,
      done: false,
      error: undefined,
      handle: undefined as unknown as SimulationProcessHandle,
    };
    const simulation = this;
    const handle: SimulationProcessHandle = {
      id,
      get done(): boolean {
        return record.done;
      },
      get error(): unknown {
        return record.error;
      },
      cancel(): boolean {
        return simulation.cancelProcess(id);
      },
    };
    record.handle = handle;
    this._processes.set(id, record);
    this.advanceProcess(record);
    return handle;
  }

  /** Alias for {@link spawn}. */
  process(
    process: SimulationProcessFactory | SimulationProcessGenerator,
  ): SimulationProcessHandle {
    return this.spawn(process);
  }

  /** O(1): cancels a generator process and its pending wakeup. */
  cancelProcess(id: number): boolean {
    assertInteger(id, "id");
    const record = this._processes.get(id);
    if (record === undefined || record.done) {
      return false;
    }
    record.done = true;
    if (record.wakeupId !== null) {
      const wakeup = record.wakeupId;
      record.wakeupId = null;
      this.cancel(wakeup);
    }
    try {
      record.iterator.return?.(undefined);
    } catch (error) {
      record.error = error;
    }
    return true;
  }

  /** O(E + S): cancels all events and processes and clears statistics. */
  clear(): this {
    for (const record of this._processes.values()) {
      if (!record.done) {
        record.done = true;
        try {
          record.iterator.return?.(undefined);
        } catch {
          // Clearing a simulation discards process errors.
        }
      }
    }
    this._processes.clear();
    this._stats.clear();
    this._pending.clear();
    this._events.clear();
    this._queue.clear();
    this._now = this._startTime;
    this._processed = 0;
    return this;
  }

  /** O(n + E + S): validates the event queue, pending buffer, live events, and statistics. */
  validate(): true | string {
    const queueStatus = this._queue.validate();
    if (queueStatus !== true) {
      return `event queue: ${queueStatus}`;
    }
    const eventsStatus = this._events.validate();
    if (eventsStatus !== true) {
      return `event map: ${eventsStatus}`;
    }
    if (!Number.isInteger(this._processed) || this._processed < 0) {
      return "processed event count is invalid";
    }
    if (!Number.isFinite(this._now) || this._now < this._startTime) {
      return "simulation clock is invalid";
    }
    const seenPending = new Set<SimEvent>();
    let activePending = 0;
    for (const pending of this._pending) {
      const event = pending.event;
      if (seenPending.has(event)) {
        return "pending buffer contains a duplicate event";
      }
      seenPending.add(event);
      if (!event.canceled && this._events.get(event.id)?.event === event) {
        activePending++;
      }
    }
    const quantizedWheel =
      this._queue instanceof TimingWheel && this._queue.tickSize > 1;
    for (const [id, record] of this._events) {
      if (record.event.id !== id) {
        return "event map key does not match event id";
      }
      if (record.event.canceled) {
        return "live event is marked cancelled";
      }
      if (record.event.id >= this._nextEventId) {
        return "event id is not below the next id";
      }
      if (
        !quantizedWheel &&
        !seenPending.has(record.event) &&
        record.event.time < this._now
      ) {
        return "active event is before the simulation clock";
      }
      if (typeof record.event.callback !== "function") {
        return "active event has a non-function handler";
      }
      if (record.event.time < 0) {
        return "active event has a negative time";
      }
    }
    if (this._events.size !== this._queue.size + activePending) {
      return "event map size does not match queue plus pending events";
    }
    for (const record of this._processes.values()) {
      if (!record.done) {
        if (record.wakeupId === null) {
          return "active process has no pending wakeup";
        }
        if (!this._events.has(record.wakeupId)) {
          return "active process wakeup is missing from the event map";
        }
      }
    }
    return true;
  }

  private resolveWait(value: unknown): number {
    if (typeof value === "number") {
      return requireNonNegative(value, "wait delay");
    }
    if (value !== null && typeof value === "object") {
      const token = value as { type?: unknown; delay?: unknown; time?: unknown };
      if (token.type === "wait") {
        return requireNonNegative(token.delay, "wait delay");
      }
      if (token.type === "waitUntil") {
        const at = requireFinite(token.time, "wait time");
        if (at < this._now) {
          throw new RangeError("cannot wait until a time before now");
        }
        return at - this._now;
      }
    }
    throw new TypeError(
      "process yielded a value that is not a delay, sim.wait(), or sim.waitUntil()",
    );
  }

  private advanceProcess(record: ProcessRecord): void {
    if (record.done) {
      return;
    }
    record.wakeupId = null;
    let result: IteratorResult<unknown, unknown>;
    try {
      result = record.iterator.next(this._now);
    } catch (error) {
      record.error = error;
      record.done = true;
      return;
    }
    if (result.done) {
      record.done = true;
      return;
    }
    let delay: number;
    try {
      delay = this.resolveWait(result.value);
    } catch (error) {
      record.error = error;
      record.done = true;
      return;
    }
    const wakeupId = this.schedule(this._now + delay, () => {
      record.wakeupId = null;
      this.advanceProcess(record);
    });
    record.wakeupId = wakeupId;
  }

  private deliveryTimeFor(peek: number): number {
    if (this._queue instanceof TimingWheel && this._queue.tickSize > 1) {
      return Math.ceil(peek / this._queue.tickSize) * this._queue.tickSize;
    }
    return peek;
  }

  private nextTime(): number | undefined {
    const pending = this.nextPending();
    const queuePeek = this._queue.peekTime();
    const queueTime = queuePeek === undefined
      ? undefined
      : this.deliveryTimeFor(queuePeek);
    if (pending === undefined) {
      return queueTime;
    }
    if (queueTime === undefined || pending.deliveryTime <= queueTime) {
      return pending.deliveryTime;
    }
    return queueTime;
  }

  private nextPending(): PendingEvent | undefined {
    while (!this._pending.isEmpty()) {
      const front = this._pending.front() as PendingEvent;
      const event = front.event;
      if (
        event.canceled ||
        this._events.get(event.id)?.event !== event
      ) {
        this._pending.popFront();
        continue;
      }
      return front;
    }
    return undefined;
  }

  private fillPending(): boolean {
    const peek = this._queue.peekTime();
    if (peek === undefined) {
      return false;
    }
    const deliveryTime = this.deliveryTimeFor(peek);
    const due = this._queue.advance(deliveryTime);
    if (due.length === 0) {
      return false;
    }
    for (const event of due) {
      this._pending.pushBack({ event, deliveryTime });
    }
    return true;
  }
}
