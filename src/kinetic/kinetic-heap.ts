import { KineticBase, TIME_EPSILON } from "./base.ts";
import type { KineticItem } from "./base.ts";
import type { KineticEvent } from "./event-queue.ts";
import {
  firstRootWithRightSign,
  rightSign,
  subtractPolynomials,
} from "./polynomial.ts";
import type {
  KineticMaximum,
  KineticOptions,
} from "./types.ts";

interface HeapEvent {
  readonly index: number;
}

function childKey(index: number): string {
  return `h:${index}`;
}

/**
 * Kinetic heap. A binary max-heap whose certificates are the parent-child
 * comparisons; when a child overtakes its parent the two swap and the affected
 * positions are repaired, so each event costs O(log n) swaps and certificate
 * updates. The maximum is read from the root along coordinate 0, with ties
 * broken in the right-limit by ascending id (larger id wins an exact tie).
 */
export class KineticHeap<T>
  extends KineticBase<T, HeapEvent>
  implements KineticMaximum<T>
{
  private readonly _heap: number[] = [];
  private readonly _index = new Map<number, number>();

  constructor(options: KineticOptions) {
    super(options);
  }

  /** O(degree) right-limit comparison along coordinate 0, ties by id. */
  private compareIds(left: number, right: number): number {
    const difference = subtractPolynomials(
      this.polynomial(left, 0),
      this.polynomial(right, 0),
    );
    const position = rightSign(difference, this._now);
    return position !== 0 ? position : left - right;
  }

  /** O(1): id of the current maximum, or `undefined`. */
  max(): number | undefined {
    return this._heap[0];
  }

  private pairTime(challenger: number, parent: number): number {
    if (this.compareIds(challenger, parent) > 0) {
      return this._now;
    }
    const difference = subtractPolynomials(
      this.polynomial(challenger, 0),
      this.polynomial(parent, 0),
    );
    return firstRootWithRightSign(difference, this._now, TIME_EPSILON, 1);
  }

  private swap(left: number, right: number): void {
    const heap = this._heap;
    const leftValue = heap[left] as number;
    const rightValue = heap[right] as number;
    heap[left] = rightValue;
    heap[right] = leftValue;
    this._index.set(rightValue, left);
    this._index.set(leftValue, right);
  }

  private refreshCert(index: number): void {
    if (index <= 0 || index >= this._heap.length) {
      this._events.cancel(childKey(index));
      return;
    }
    const parent = (index - 1) >> 1;
    const child = this._heap[index] as number;
    const parentValue = this._heap[parent] as number;
    const key = childKey(index);
    const time = this.pairTime(child, parentValue);
    if (Number.isFinite(time)) {
      this._events.schedule(key, time, { index }, index);
    } else {
      this._events.cancel(key);
    }
  }

  private refreshMany(indices: Iterable<number>): void {
    const affected = new Set<number>();
    for (const index of indices) {
      affected.add(index);
      if (index > 0) {
        affected.add((index - 1) >> 1);
      }
      affected.add(index * 2 + 1);
      affected.add(index * 2 + 2);
    }
    for (const index of affected) {
      this.refreshCert(index);
    }
  }

  private siftUp(index: number, affected: Set<number>): void {
    let current = index;
    while (current > 0) {
      const parent = (current - 1) >> 1;
      if (this.compareIds(this._heap[current] as number, this._heap[parent] as number) <= 0) {
        break;
      }
      this.swap(current, parent);
      affected.add(current);
      affected.add(parent);
      current = parent;
    }
  }

  private siftDown(index: number, affected: Set<number>): void {
    let current = index;
    const length = this._heap.length;
    for (;;) {
      const left = current * 2 + 1;
      const right = left + 1;
      let largest = current;
      if (
        left < length &&
        this.compareIds(this._heap[left] as number, this._heap[largest] as number) > 0
      ) {
        largest = left;
      }
      if (
        right < length &&
        this.compareIds(this._heap[right] as number, this._heap[largest] as number) > 0
      ) {
        largest = right;
      }
      if (largest === current) {
        break;
      }
      this.swap(current, largest);
      affected.add(current);
      affected.add(largest);
      current = largest;
    }
  }

  protected onInsert(id: number): void {
    const index = this._heap.length;
    this._heap.push(id);
    this._index.set(id, index);
    const affected = new Set<number>([index]);
    this.siftUp(index, affected);
    this.refreshMany(affected);
  }

  protected onDelete(item: KineticItem<T>): void {
    const index = this._index.get(item.id);
    if (index === undefined) {
      throw new Error("object is missing from the heap");
    }
    const last = this._heap.length - 1;
    const affected = new Set<number>();
    if (index !== last) {
      this.swap(index, last);
      this._heap.pop();
      this._index.delete(item.id);
      affected.add(index);
      const parent = (index - 1) >> 1;
      if (
        index > 0 &&
        this.compareIds(this._heap[index] as number, this._heap[parent] as number) > 0
      ) {
        this.siftUp(index, affected);
      } else {
        this.siftDown(index, affected);
      }
    } else {
      this._heap.pop();
      this._index.delete(item.id);
    }
    this._events.cancel(childKey(last));
    this.refreshMany(affected);
  }

  protected onSetTrajectory(item: KineticItem<T>): void {
    const index = this._index.get(item.id);
    if (index === undefined) {
      throw new Error("object is missing from the heap");
    }
    const affected = new Set<number>([index]);
    const parent = (index - 1) >> 1;
    if (
      index > 0 &&
      this.compareIds(this._heap[index] as number, this._heap[parent] as number) > 0
    ) {
      this.siftUp(index, affected);
    } else {
      this.siftDown(index, affected);
    }
    this.refreshMany(affected);
  }

  protected processEvent(event: KineticEvent<HeapEvent>): boolean {
    const index = event.data.index;
    const length = this._heap.length;
    if (index <= 0 || index >= length) {
      return false;
    }
    const parent = (index - 1) >> 1;
    const child = this._heap[index] as number;
    const parentValue = this._heap[parent] as number;
    if (this.compareIds(child, parentValue) <= 0) {
      this.refreshCert(index);
      return false;
    }
    const affected = new Set<number>([index, parent]);
    this.swap(index, parent);
    this.siftDown(index, affected);
    this.siftUp(parent, affected);
    this.refreshMany(affected);
    return true;
  }

  protected validateStructure(): true | string {
    if (this._heap.length !== this._size) {
      return `heap has ${this._heap.length} slots but size is ${this._size}`;
    }
    if (this._index.size !== this._size) {
      return `index has ${this._index.size} entries but size is ${this._size}`;
    }
    for (let index = 0; index < this._heap.length; index++) {
      const id = this._heap[index] as number;
      if (!this._items.has(id)) {
        return `heap references missing object ${id}`;
      }
      if (this._index.get(id) !== index) {
        return `object ${id} has the wrong index`;
      }
    }
    for (let index = 1; index < this._heap.length; index++) {
      const parent = (index - 1) >> 1;
      if (
        this.compareIds(this._heap[parent] as number, this._heap[index] as number) < 0
      ) {
        return `heap order is violated at index ${index}`;
      }
    }
    const expectedTimes = new Map<string, number>();
    for (let index = 1; index < this._heap.length; index++) {
      const parent = (index - 1) >> 1;
      const time = this.pairTime(this._heap[index] as number, this._heap[parent] as number);
      if (Number.isFinite(time)) {
        expectedTimes.set(childKey(index), time);
      }
    }
    for (const [key, time] of expectedTimes) {
      if (!this.sameTime(time, this._events.timeFor(key))) {
        return `certificate ${key} is stale`;
      }
    }
    for (const key of this._events.keys()) {
      if (!expectedTimes.has(key)) {
        return `unexpected certificate ${key}`;
      }
    }
    return true;
  }
}
