import {
  assertDefined,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import {
  ConsCell,
  cons,
  listFromArray,
  listToArray,
  reverseList,
  walkList,
} from "./cons-cell.ts";
import type { PersistentDeque as PersistentDequeContract } from "./types.ts";

/** O(n): builds a balanced two-list deque from front-to-back order. */
function buildBalanced<T>(values: readonly T[]): PersistentDeque<T> {
  if (values.length === 0) {
    return PersistentDeque.empty<T>();
  }
  if (values.length === 1) {
    return PersistentDeque.fromParts(
      cons(values[0] as T, null),
      null,
      1,
    );
  }
  const middle = Math.floor(values.length / 2);
  const front = listFromArray(values.slice(0, middle));
  const back = listFromArray(values.slice(middle).reverse());
  return PersistentDeque.fromParts(front, back, values.length);
}

/**
 * Immutable real-time-style deque built from two shared cons lists: `front`
 * holds the front half in order and `back` holds the back half reversed, so
 * both heads are the deque's endpoints. Pushes and `front`/`back` are O(1).
 * A pop that empties one half rebuilds both halves by splitting the remaining
 * elements, which makes pops O(1) amortized.
 */
export class PersistentDeque<T> implements PersistentDequeContract<T> {
  private readonly _front: ConsCell<T> | null;
  private readonly _back: ConsCell<T> | null;
  private readonly _size: number;

  private constructor(
    front: ConsCell<T> | null,
    back: ConsCell<T> | null,
    size: number,
  ) {
    this._front = front;
    this._back = back;
    this._size = size;
  }

  /** O(1): the empty deque. */
  static empty<T>(): PersistentDeque<T> {
    return new PersistentDeque<T>(null, null, 0);
  }

  /** O(1): internal constructor used by the balancing helpers. */
  static fromParts<T>(
    front: ConsCell<T> | null,
    back: ConsCell<T> | null,
    size: number,
  ): PersistentDeque<T> {
    return new PersistentDeque<T>(front, back, size);
  }

  /** O(n): pushes values onto the back in iteration order. */
  static from<T>(values: Iterable<T>): PersistentDeque<T> {
    return buildBalanced(Array.from(values));
  }

  /** O(size of json): restores a deque serialized by {@link serialize}. */
  static deserialize<T>(json: unknown): PersistentDeque<T> {
    const record = parseSerialized(json, "PersistentDeque");
    const values = readArray(record, "values");
    const items: T[] = [];
    for (let index = 0; index < values.length; index++) {
      items.push(readValue<T>(values[index], `values[${index}]`));
    }
    return buildBalanced(items);
  }

  /** O(1). */
  get size(): number {
    return this._size;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this._size === 0;
  }

  /** O(1): returns a new deque with `value` at the front. */
  pushFront(value: T): PersistentDeque<T> {
    assertDefined(value, "value");
    return new PersistentDeque<T>(
      cons(value, this._front),
      this._back,
      this._size + 1,
    );
  }

  /** O(1): returns a new deque with `value` at the back. */
  pushBack(value: T): PersistentDeque<T> {
    assertDefined(value, "value");
    if (this._size === 0) {
      return new PersistentDeque<T>(cons(value, null), null, 1);
    }
    return new PersistentDeque<T>(
      this._front,
      cons(value, this._back),
      this._size + 1,
    );
  }

  /** O(1): the front value, or undefined when empty. */
  front(): T | undefined {
    if (this._front !== null) {
      return this._front.value;
    }
    return this._back === null ? undefined : this._back.last.value;
  }

  /** O(1): the back value, or undefined when empty. */
  back(): T | undefined {
    if (this._back !== null) {
      return this._back.value;
    }
    return this._front === null ? undefined : this._front.last.value;
  }

  /** O(1) amortized: returns a new deque without its front value. */
  popFront(): PersistentDeque<T> {
    if (this._size === 0) {
      return this;
    }
    const front = this._front!.next;
    const remaining = this._size - 1;
    if (remaining === 0) {
      return PersistentDeque.empty<T>();
    }
    if (front === null) {
      return this.rebalance(null, this._back, remaining);
    }
    return new PersistentDeque<T>(front, this._back, remaining);
  }

  /** O(1) amortized: returns a new deque without its back value. */
  popBack(): PersistentDeque<T> {
    if (this._size === 0) {
      return this;
    }
    const remaining = this._size - 1;
    if (this._back !== null) {
      const back = this._back.next;
      if (back !== null) {
        return new PersistentDeque<T>(this._front, back, remaining);
      }
      if (remaining === 0) {
        return PersistentDeque.empty<T>();
      }
      return this.rebalance(this._front, null, remaining);
    }
    const values = listToArray(this._front);
    values.pop();
    return buildBalanced(values);
  }

  /**
   * O(n) rebuild used only when one half empties: materializes the remaining
   * front-to-back order and splits it into two balanced halves.
   */
  private rebalance(
    front: ConsCell<T> | null,
    back: ConsCell<T> | null,
    size: number,
  ): PersistentDeque<T> {
    if (size === 0) {
      return PersistentDeque.empty<T>();
    }
    if (size === 1) {
      const value = front !== null ? front.value : back!.value;
      return new PersistentDeque<T>(cons(value, null), null, 1);
    }
    if (front === null) {
      return buildBalanced(listToArray(reverseList(back)));
    }
    if (back === null) {
      return buildBalanced(listToArray(front));
    }
    return new PersistentDeque<T>(front, back, size);
  }

  /** O(n): front-to-back order. */
  toArray(): T[] {
    const values = listToArray(this._front);
    if (this._back !== null) {
      const tail = listToArray(this._back);
      for (let index = tail.length - 1; index >= 0; index--) {
        values.push(tail[index] as T);
      }
    }
    return values;
  }

  /** O(n) snapshot; the deque is immutable. */
  [Symbol.iterator](): IterableIterator<T> {
    return this.toArray()[Symbol.iterator]();
  }

  /**
   * O(n): checks both chains, the cached sizes and last pointers, the endpoint
   * invariants, and the total count.
   */
  validate(): true | string {
    if (!Number.isSafeInteger(this._size) || this._size < 0) {
      return "size is not a non-negative integer";
    }
    const front = walkList(this._front);
    if (typeof front === "string") {
      return `front: ${front}`;
    }
    const back = walkList(this._back);
    if (typeof back === "string") {
      return `back: ${back}`;
    }
    if (front.length + back.length !== this._size) {
      return `size ${this._size} does not match ${front.length + back.length} cells`;
    }
    if (this._size === 0) {
      return front.length === 0 && back.length === 0
        ? true
        : "empty deque has cells";
    }
    if (
      this._size === 1 &&
      !(
        (front.length === 1 && back.length === 0) ||
        (front.length === 0 && back.length === 1)
      )
    ) {
      return "a one-value deque is split across both halves";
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
