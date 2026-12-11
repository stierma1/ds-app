import {
  assertDefined,
  assertInteger,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import { ConsCell, cons, walkList } from "./cons-cell.ts";
import type { PersistentList as PersistentListContract } from "./types.ts";

/**
 * Persistent singly linked list: shared cons cells, so `push`, `pop`, and
 * `peek` are O(1) and every version shares its entire tail with the previous
 * one. `push` prepends; iteration yields the most recently pushed value first.
 *
 * The receiver is never mutated. Popping an empty list returns the receiver,
 * and `clear()` throws `UnsupportedError` because immutability is the point.
 */
export class PersistentList<T> implements PersistentListContract<T> {
  private readonly _head: ConsCell<T> | null;
  private readonly _size: number;

  private constructor(head: ConsCell<T> | null, size: number) {
    this._head = head;
    this._size = size;
  }

  /** O(1): the empty list. */
  static empty<T>(): PersistentList<T> {
    return new PersistentList<T>(null, 0);
  }

  /** O(n): builds a list from `values`, whose first element becomes the head. */
  static from<T>(values: Iterable<T>): PersistentList<T> {
    const items = Array.from(values);
    let list = PersistentList.empty<T>();
    for (let index = items.length - 1; index >= 0; index--) {
      list = list.push(items[index] as T);
    }
    return list;
  }

  /** O(size of json): restores a list serialized by {@link serialize}. */
  static deserialize<T>(json: unknown): PersistentList<T> {
    const record = parseSerialized(json, "PersistentList");
    const values = readArray(record, "values");
    let list = PersistentList.empty<T>();
    for (let index = values.length - 1; index >= 0; index--) {
      list = list.push(readValue<T>(values[index], `values[${index}]`));
    }
    return list;
  }

  /** O(1). */
  get size(): number {
    return this._size;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this._size === 0;
  }

  /** O(1): returns a new list with `value` at the head. */
  push(value: T): PersistentList<T> {
    assertDefined(value, "value");
    return new PersistentList<T>(cons(value, this._head), this._size + 1);
  }

  /** O(1): returns the tail; the receiver is returned unchanged when empty. */
  pop(): PersistentList<T> {
    if (this._head === null) {
      return this;
    }
    return new PersistentList<T>(this._head.next, this._size - 1);
  }

  /** O(1): the most recently pushed value, or undefined when empty. */
  peek(): T | undefined {
    return this._head === null ? undefined : this._head.value;
  }

  /** O(index): walks from the head; undefined when the index is out of range. */
  get(index: number): T | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return undefined;
    }
    let cell = this._head;
    for (let step = 0; step < index; step++) {
      cell = cell!.next;
    }
    return cell!.value;
  }

  /** O(n): head-first order. */
  toArray(): T[] {
    const values: T[] = [];
    for (let cell = this._head; cell !== null; cell = cell.next) {
      values.push(cell.value);
    }
    return values;
  }

  /** O(n) to build the snapshot; the list cannot change afterwards. */
  [Symbol.iterator](): IterableIterator<T> {
    return this.toArray()[Symbol.iterator]();
  }

  /** O(n): walks the whole chain, checking cells and the cached size. */
  validate(): true | string {
    const walked = walkList(this._head);
    if (typeof walked === "string") {
      return walked;
    }
    if (walked.length !== this._size) {
      return `size ${this._size} does not match chain length ${walked.length}`;
    }
    return true;
  }

  /** O(n): `{ type, version, values }` in head-first order. */
  serialize(): string {
    return serializeRecord("PersistentList", { values: this.toArray() });
  }

  /** O(1): immutable structures have no mutable clear. */
  clear(): void {
    throw new UnsupportedError("PersistentList is immutable");
  }
}
