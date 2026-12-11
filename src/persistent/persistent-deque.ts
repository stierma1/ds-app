import {
  assertDefined,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { PersistentDeque as PersistentDequeContract } from "./types.ts";

/**
 * Balance factor `c` of Okasaki's real-time deque: neither half may hold more
 * than `c` times the other plus one. Okasaki proves the schedules keep every
 * operation O(1) worst case for c = 2 or c = 3.
 */
const C = 3;

/** One forced stream cell. */
interface Cell<T> {
  readonly head: T;
  readonly tail: Stream<T>;
}

/**
 * A memoized lazy list node: the suspended computation runs at most once and
 * its result is cached, so every version that shares the node shares the
 * work. Forcing is invisible to callers (the value never changes), which is
 * what keeps the deque's O(1) bounds valid under persistence.
 */
class Stream<T> {
  private _thunk: (() => Cell<T> | null) | null;
  private _cell: Cell<T> | null;

  constructor(thunk: (() => Cell<T> | null) | null, cell: Cell<T> | null) {
    this._thunk = thunk;
    this._cell = cell;
  }

  /** O(1) per the real-time schedule: evaluates the suspension once. */
  force(): Cell<T> | null {
    const thunk = this._thunk;
    if (thunk !== null) {
      this._thunk = null;
      this._cell = thunk();
    }
    return this._cell;
  }
}

const NIL = new Stream<never>(null, null);

function nil<T>(): Stream<T> {
  return NIL as Stream<T>;
}

/** O(1): an already-forced cell. */
function eager<T>(head: T, tail: Stream<T>): Stream<T> {
  return new Stream<T>(null, { head, tail });
}

/** O(1): a suspended computation. */
function lazy<T>(thunk: () => Cell<T> | null): Stream<T> {
  return new Stream<T>(thunk, null);
}

/** O(1): advances a schedule by one cell, forcing it. */
function exec1<T>(stream: Stream<T>): Stream<T> {
  const cell = stream.force();
  return cell === null ? stream : cell.tail;
}

/** O(1), incremental: the first `count` values of `stream`. */
function take<T>(count: number, stream: Stream<T>): Stream<T> {
  if (count === 0) {
    return nil<T>();
  }
  return lazy(() => {
    const cell = stream.force();
    return cell === null ? null : { head: cell.head, tail: take(count - 1, cell.tail) };
  });
}

/** O(count): skips up to `count` cells; only ever called with count <= C. */
function drop<T>(count: number, stream: Stream<T>): Stream<T> {
  let rest = stream;
  for (let step = 0; step < count; step++) {
    const cell = rest.force();
    if (cell === null) {
      break;
    }
    rest = cell.tail;
  }
  return rest;
}

/** O(min(count, |stream|)): `reverse(take(count, stream)) ++ acc`, built eagerly. */
function prependReversed<T>(count: number, stream: Stream<T>, acc: Stream<T>): Stream<T> {
  let result = acc;
  let rest = stream;
  for (let step = 0; step < count; step++) {
    const cell = rest.force();
    if (cell === null) {
      break;
    }
    result = eager(cell.head, result);
    rest = cell.tail;
  }
  return result;
}

/**
 * Lazily `keep ++ reverse(long) ++ acc`, reversing `C` cells of `long` per
 * cell of `keep`, so each forced cell costs O(1). When `keep` runs out, at
 * most O(C) cells of `long` remain.
 */
function rotateRev<T>(keep: Stream<T>, long: Stream<T>, acc: Stream<T>): Stream<T> {
  return lazy(() => {
    const cell = keep.force();
    if (cell === null) {
      return prependReversed(Number.POSITIVE_INFINITY, long, acc).force();
    }
    return {
      head: cell.head,
      tail: rotateRev(cell.tail, drop(C, long), prependReversed(C, long, acc)),
    };
  });
}

/**
 * Lazily `keep ++ reverse(drop(count, long))`, dropping `C` cells of `long`
 * per cell of `keep` before handing over to {@link rotateRev}.
 */
function rotateDrop<T>(keep: Stream<T>, count: number, long: Stream<T>): Stream<T> {
  return lazy(() => {
    if (count < C) {
      return rotateRev(keep, drop(count, long), nil<T>()).force();
    }
    const cell = keep.force() as Cell<T>;
    return {
      head: cell.head,
      tail: rotateDrop(cell.tail, count - C, drop(C, long)),
    };
  });
}

/** O(n): an eager stream holding `values[from..to)` in order. */
function streamOf<T>(values: readonly T[], from: number, to: number): Stream<T> {
  let stream = nil<T>();
  for (let index = to - 1; index >= from; index--) {
    stream = eager(values[index] as T, stream);
  }
  return stream;
}

/**
 * Immutable double-ended queue: Okasaki's real-time deque. The front half is
 * a memoized lazy stream in order and the back half a lazy stream in reverse,
 * so both heads are the deque's endpoints. When one half grows past `C` times
 * the other plus one, the halves are rotated into balance *lazily*: the
 * rotation is a chain of suspensions, and each half carries a schedule (a
 * suffix of itself) that every operation advances by one or two cells. The
 * schedule forces the rotation before any pop can reach an unforced cell, so
 * every push, pop, and endpoint read is O(1) worst case, with O(1) new cells
 * per operation, even when old versions are reused.
 */
export class PersistentDeque<T> implements PersistentDequeContract<T> {
  private readonly _front: Stream<T>;
  private readonly _frontSize: number;
  private readonly _frontSchedule: Stream<T>;
  private readonly _back: Stream<T>;
  private readonly _backSize: number;
  private readonly _backSchedule: Stream<T>;

  private constructor(
    front: Stream<T>,
    frontSize: number,
    frontSchedule: Stream<T>,
    back: Stream<T>,
    backSize: number,
    backSchedule: Stream<T>,
  ) {
    this._front = front;
    this._frontSize = frontSize;
    this._frontSchedule = frontSchedule;
    this._back = back;
    this._backSize = backSize;
    this._backSchedule = backSchedule;
  }

  /** O(1): the empty deque. */
  static empty<T>(): PersistentDeque<T> {
    return new PersistentDeque<T>(nil(), 0, nil(), nil(), 0, nil());
  }

  /** O(n): a balanced deque holding `values` in front-to-back order. */
  static from<T>(values: Iterable<T>): PersistentDeque<T> {
    const items = Array.from(values);
    for (let index = 0; index < items.length; index++) {
      assertDefined(items[index], `values[${index}]`);
    }
    return PersistentDeque.balanced(items);
  }

  /** O(size of json): restores a deque serialized by {@link serialize}. */
  static deserialize<T>(json: unknown): PersistentDeque<T> {
    const record = parseSerialized(json, "PersistentDeque");
    const values = readArray(record, "values");
    const items: T[] = [];
    for (let index = 0; index < values.length; index++) {
      items.push(readValue<T>(values[index], `values[${index}]`));
    }
    return PersistentDeque.balanced(items);
  }

  /** O(n): splits `items` into two fully forced halves with empty schedules. */
  private static balanced<T>(items: readonly T[]): PersistentDeque<T> {
    const frontSize = Math.ceil(items.length / 2);
    const front = streamOf(items, 0, frontSize);
    let back = nil<T>();
    for (let index = frontSize; index < items.length; index++) {
      back = eager(items[index] as T, back);
    }
    return new PersistentDeque<T>(
      front,
      frontSize,
      nil(),
      back,
      items.length - frontSize,
      nil(),
    );
  }

  /** O(1): restores the balance invariant by starting a lazy rotation if needed. */
  private static check<T>(
    front: Stream<T>,
    frontSize: number,
    frontSchedule: Stream<T>,
    back: Stream<T>,
    backSize: number,
    backSchedule: Stream<T>,
  ): PersistentDeque<T> {
    const total = frontSize + backSize;
    if (frontSize > C * backSize + 1) {
      const keepFront = Math.floor(total / 2);
      const newFront = take(keepFront, front);
      const newBack = rotateDrop(back, keepFront, front);
      return new PersistentDeque<T>(
        newFront,
        keepFront,
        newFront,
        newBack,
        total - keepFront,
        newBack,
      );
    }
    if (backSize > C * frontSize + 1) {
      const keepBack = Math.floor(total / 2);
      const newBack = take(keepBack, back);
      const newFront = rotateDrop(front, keepBack, back);
      return new PersistentDeque<T>(
        newFront,
        total - keepBack,
        newFront,
        newBack,
        keepBack,
        newBack,
      );
    }
    return new PersistentDeque<T>(front, frontSize, frontSchedule, back, backSize, backSchedule);
  }

  /** O(1). */
  get size(): number {
    return this._frontSize + this._backSize;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this.size === 0;
  }

  /** O(1) worst case: returns a new deque with `value` at the front. */
  pushFront(value: T): PersistentDeque<T> {
    assertDefined(value, "value");
    return PersistentDeque.check(
      eager(value, this._front),
      this._frontSize + 1,
      exec1(this._frontSchedule),
      this._back,
      this._backSize,
      exec1(this._backSchedule),
    );
  }

  /** O(1) worst case: returns a new deque with `value` at the back. */
  pushBack(value: T): PersistentDeque<T> {
    assertDefined(value, "value");
    return PersistentDeque.check(
      this._front,
      this._frontSize,
      exec1(this._frontSchedule),
      eager(value, this._back),
      this._backSize + 1,
      exec1(this._backSchedule),
    );
  }

  /**
   * O(1): the front value, or undefined when empty. A one-value deque may keep
   * its value in the back half.
   */
  front(): T | undefined {
    const cell = this._front.force();
    if (cell !== null) {
      return cell.head;
    }
    return this._back.force()?.head;
  }

  /** O(1): the back value, or undefined when empty. */
  back(): T | undefined {
    const cell = this._back.force();
    if (cell !== null) {
      return cell.head;
    }
    return this._front.force()?.head;
  }

  /** O(1) worst case: a new deque without its front value; empty returns itself. */
  popFront(): PersistentDeque<T> {
    const cell = this._front.force();
    if (cell === null) {
      return this._backSize === 0 ? this : PersistentDeque.empty<T>();
    }
    return PersistentDeque.check(
      cell.tail,
      this._frontSize - 1,
      exec1(exec1(this._frontSchedule)),
      this._back,
      this._backSize,
      exec1(exec1(this._backSchedule)),
    );
  }

  /** O(1) worst case: a new deque without its back value; empty returns itself. */
  popBack(): PersistentDeque<T> {
    const cell = this._back.force();
    if (cell === null) {
      return this._frontSize === 0 ? this : PersistentDeque.empty<T>();
    }
    return PersistentDeque.check(
      this._front,
      this._frontSize,
      exec1(exec1(this._frontSchedule)),
      cell.tail,
      this._backSize - 1,
      exec1(exec1(this._backSchedule)),
    );
  }

  /** O(n): front-to-back order. */
  toArray(): T[] {
    const values: T[] = [];
    for (let cell = this._front.force(); cell !== null; cell = cell.tail.force()) {
      values.push(cell.head);
    }
    const start = values.length;
    for (let cell = this._back.force(); cell !== null; cell = cell.tail.force()) {
      values.push(cell.head);
    }
    // The back half is stored newest-first; reverse it in place.
    for (let left = start, right = values.length - 1; left < right; left++, right--) {
      const swap = values[left] as T;
      values[left] = values[right] as T;
      values[right] = swap;
    }
    return values;
  }

  /** O(n) snapshot; the deque is immutable. */
  [Symbol.iterator](): IterableIterator<T> {
    return this.toArray()[Symbol.iterator]();
  }

  /**
   * O(n): checks each half's length against its cached size, defined values,
   * the balance invariant (neither half exceeds `C` times the other plus one),
   * and that each schedule is a suffix of its half. Walking the halves forces
   * pending suspensions, which changes no observable value.
   */
  validate(): true | string {
    for (const [name, size] of [
      ["front", this._frontSize],
      ["back", this._backSize],
    ] as const) {
      if (!Number.isSafeInteger(size) || size < 0) {
        return `${name} size is not a non-negative integer`;
      }
    }
    const front = walkHalf(this._front, this._frontSize, this._frontSchedule);
    if (front !== true) {
      return `front: ${front}`;
    }
    const back = walkHalf(this._back, this._backSize, this._backSchedule);
    if (back !== true) {
      return `back: ${back}`;
    }
    if (this._frontSize > C * this._backSize + 1 || this._backSize > C * this._frontSize + 1) {
      return `halves of ${this._frontSize} and ${this._backSize} values are out of balance`;
    }
    return true;
  }

  /** O(n): `{ type, version, values }` in front-to-back order. */
  serialize(): string {
    return serializeRecord("PersistentDeque", { values: this.toArray() });
  }

  /** O(1): immutable structures have no mutable clear. */
  clear(): void {
    throw new UnsupportedError("PersistentDeque is immutable");
  }
}

/** O(n): checks one half's length, values, and that `schedule` is one of its suffixes. */
function walkHalf<T>(stream: Stream<T>, size: number, schedule: Stream<T>): true | string {
  let count = 0;
  let scheduleFound = false;
  let node = stream;
  for (;;) {
    if (node === schedule) {
      scheduleFound = true;
    }
    const cell = node.force();
    if (cell === null) {
      break;
    }
    if (cell.head === undefined) {
      return `value at index ${count} is undefined`;
    }
    count++;
    if (count > size) {
      return `holds more than its cached size ${size}`;
    }
    node = cell.tail;
  }
  if (count !== size) {
    return `cached size ${size} does not match ${count} values`;
  }
  if (!scheduleFound && schedule.force() !== null) {
    return "schedule is not a suffix of its half";
  }
  return true;
}
