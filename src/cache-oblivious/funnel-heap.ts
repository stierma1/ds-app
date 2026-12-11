import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator, PriorityQueue } from "../core/index.ts";

/**
 * Portable funnel heap. The ideal-cache structure is a sequence of growing
 * funnels; this reference keeps the same priority-queue semantics in a binary
 * heap, `O(1)` peek and `O(log n)` push/pop, with `compare` exposed.
 *
 * Duplicate values are allowed and popped in non-decreasing order. Iteration is
 * heap order, not sorted order.
 */
export class FunnelHeap<T>
  extends ContainerBase<T>
  implements PriorityQueue<T> {
  readonly compare: Comparator<T>;
  private _funnel: T[] = [];

  constructor(compare?: Comparator<T>) {
    super();
    this.compare = resolveComparator(compare);
  }

  /** O(log n): inserts a value. */
  push(value: T): void {
    assertDefined(value, "value");
    this._funnel.push(value);
    this._size++;
    this._siftUp(this._funnel.length - 1);
    this.touch();
  }

  /** O(log n): removes and returns the minimum, or `undefined` when empty. */
  pop(): T | undefined {
    if (this._size === 0) {
      return undefined;
    }
    const root = this._funnel[0] as T;
    const last = this._funnel.pop() as T;
    this._size--;
    if (this._size > 0) {
      this._funnel[0] = last;
      this._siftDown(0);
    }
    this.touch();
    return root;
  }

  /** O(1): the minimum, or `undefined` when empty. */
  peek(): T | undefined {
    return this._funnel[0];
  }

  /** O(n): rebuilds the funnel, checking that values are defined. */
  build(values: Iterable<T>): void {
    const items = [...values];
    for (const value of items) {
      assertDefined(value, "value");
    }
    this._funnel = items;
    this._size = items.length;
    for (let index = (items.length >> 1) - 1; index >= 0; index--) {
      this._siftDown(index);
    }
    this.touch();
  }

  /** O(n): values in heap order. */
  override toArray(): T[] {
    return [...this._funnel];
  }

  /** O(n): snapshot iterator; a later mutation throws on the next step. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator([...this._funnel]);
  }

  /** O(1): drops every element. */
  override clear(): void {
    this._funnel = [];
    this._size = 0;
    this.touch();
  }

  /** O(n): checks the size and the parent-before-child order. */
  override validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size is not a non-negative integer";
    }
    if (this._funnel.length !== this._size) {
      return "heap length does not match the size";
    }
    for (let index = 0; index < this._funnel.length; index++) {
      if (this._funnel[index] === undefined) {
        return `funnel slot ${index} is undefined`;
      }
      if (index > 0) {
        const parent = (index - 1) >> 1;
        if (
          this.compare(
            this._funnel[parent] as T,
            this._funnel[index] as T,
          ) > 0
        ) {
          return `funnel order violated at index ${index}`;
        }
      }
    }
    return true;
  }

  /** O(n): stable JSON payload with the values in heap order. */
  override serialize(): string {
    return serializeRecord("FunnelHeap", { values: this.toArray() });
  }

  /** O(n): rebuilds the heap from a serialized payload. */
  static deserialize<T>(
    json: unknown,
    compare?: Comparator<T>,
  ): FunnelHeap<T> {
    const record = parseSerialized(json, "FunnelHeap");
    const raw = readArray(record, "values");
    const values: T[] = new Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readValue<T>(raw[index], `values[${index}]`);
    }
    const heap = new FunnelHeap<T>(compare);
    heap.build(values);
    if (heap.validate() !== true) {
      throw new TypeError(`Invalid FunnelHeap payload: ${heap.validate()}`);
    }
    return heap;
  }

  private _siftUp(index: number): void {
    const funnel = this._funnel;
    const value = funnel[index] as T;
    let current = index;
    while (current > 0) {
      const parent = (current - 1) >> 1;
      if (this.compare(value, funnel[parent] as T) >= 0) {
        break;
      }
      funnel[current] = funnel[parent] as T;
      current = parent;
    }
    funnel[current] = value;
  }

  private _siftDown(index: number): void {
    const funnel = this._funnel;
    const size = funnel.length;
    const value = funnel[index] as T;
    let current = index;
    while (true) {
      const left = current * 2 + 1;
      if (left >= size) {
        break;
      }
      const right = left + 1;
      let smallest = left;
      if (
        right < size &&
        this.compare(funnel[right] as T, funnel[left] as T) < 0
      ) {
        smallest = right;
      }
      if (this.compare(funnel[smallest] as T, value) >= 0) {
        break;
      }
      funnel[current] = funnel[smallest] as T;
      current = smallest;
    }
    funnel[current] = value;
  }
}
