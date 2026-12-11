import { KineticBase, TIME_EPSILON } from "./base.ts";
import type { KineticItem } from "./base.ts";
import type { KineticEvent } from "./event-queue.ts";
import {
  firstRootWithRightSign,
  rightSign,
  subtractPolynomials,
} from "./polynomial.ts";
import type {
  KineticOptions,
  KineticSortedList as KineticSortedListContract,
} from "./types.ts";

interface SortedEvent {
  readonly left: number;
  readonly right: number;
}

function pairKey(left: number, right: number): string {
  return `s:${left}:${right}`;
}

/**
 * Kinetic sorted list. Adjacent objects carry a certificate that the first
 * stays at or before the second; the earliest certificate failure swaps the two
 * neighbors and reschedules at most three certificates.
 *
 * Ties are resolved in the right-limit: when two positions are equal at `now`,
 * the sign of the difference polynomial's lowest non-zero derivative decides
 * the order, and identical trajectories fall back to ascending id.
 */
export class KineticSortedList<T>
  extends KineticBase<T, SortedEvent>
  implements KineticSortedListContract<T>
{
  private readonly _order: number[] = [];
  private readonly _positions = new Map<number, number>();

  constructor(options: KineticOptions) {
    super(options);
  }

  /** O(n): a copy of the maintained order at `now`. */
  order(): number[] {
    return [...this._order];
  }

  /**
   * O(degree) right-limit comparison of two objects along coordinate 0, with
   * identical trajectories ordered by ascending id.
   */
  private compareIds(left: number, right: number): number {
    const difference = subtractPolynomials(
      this.polynomial(left, 0),
      this.polynomial(right, 0),
    );
    const position = rightSign(difference, this._now);
    return position !== 0 ? position : left - right;
  }

  private pairTime(left: number, right: number): number {
    if (this.compareIds(left, right) > 0) {
      return this._now;
    }
    const difference = subtractPolynomials(
      this.polynomial(left, 0),
      this.polynomial(right, 0),
    );
    return firstRootWithRightSign(
      difference,
      this._now,
      TIME_EPSILON,
      1,
    );
  }

  private schedulePair(left: number, right: number): void {
    const key = pairKey(left, right);
    const time = this.pairTime(left, right);
    if (Number.isFinite(time)) {
      this._events.schedule(key, time, { left, right }, left);
    } else {
      this._events.cancel(key);
    }
  }

  private syncPositions(from: number): void {
    for (let index = from; index < this._order.length; index++) {
      this._positions.set(this._order[index] as number, index);
    }
  }

  protected onInsert(id: number): void {
    let low = 0;
    let high = this._order.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.compareIds(this._order[middle] as number, id) <= 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    const index = low;
    const previous = index > 0 ? (this._order[index - 1] as number) : -1;
    const next =
      index < this._order.length ? (this._order[index] as number) : -1;
    if (previous >= 0 && next >= 0) {
      this._events.cancel(pairKey(previous, next));
    }
    this._order.splice(index, 0, id);
    this.syncPositions(index);
    if (previous >= 0) {
      this.schedulePair(previous, id);
    }
    if (next >= 0) {
      this.schedulePair(id, next);
    }
  }

  protected onDelete(item: KineticItem<T>): void {
    const index = this._positions.get(item.id);
    if (index === undefined) {
      throw new Error("object is missing from the sorted order");
    }
    const previous = index > 0 ? (this._order[index - 1] as number) : -1;
    const next =
      index + 1 < this._order.length ? (this._order[index + 1] as number) : -1;
    if (previous >= 0) {
      this._events.cancel(pairKey(previous, item.id));
    }
    if (next >= 0) {
      this._events.cancel(pairKey(item.id, next));
    }
    this._order.splice(index, 1);
    this._positions.delete(item.id);
    this.syncPositions(index);
    if (previous >= 0 && next >= 0) {
      this.schedulePair(previous, next);
    }
  }

  protected onSetTrajectory(item: KineticItem<T>): void {
    for (let index = 0; index + 1 < this._order.length; index++) {
      this._events.cancel(
        pairKey(this._order[index] as number, this._order[index + 1] as number),
      );
    }
    this._order.sort((left, right) => this.compareIds(left, right));
    this._order.forEach((id, index) => this._positions.set(id, index));
    for (let index = 0; index + 1 < this._order.length; index++) {
      this.schedulePair(
        this._order[index] as number,
        this._order[index + 1] as number,
      );
    }
  }

  protected processEvent(event: KineticEvent<SortedEvent>): boolean {
    const { left, right } = event.data;
    const index = this._positions.get(left);
    if (
      index === undefined ||
      this._order[index] !== left ||
      this._order[index + 1] !== right
    ) {
      return false;
    }
    if (this.compareIds(left, right) <= 0) {
      this.schedulePair(left, right);
      return false;
    }
    const previous = index > 0 ? (this._order[index - 1] as number) : -1;
    const next =
      index + 2 < this._order.length ? (this._order[index + 2] as number) : -1;
    this._events.cancel(pairKey(left, right));
    if (previous >= 0) {
      this._events.cancel(pairKey(previous, left));
    }
    if (next >= 0) {
      this._events.cancel(pairKey(right, next));
    }
    this._order[index] = right;
    this._order[index + 1] = left;
    this._positions.set(right, index);
    this._positions.set(left, index + 1);
    if (previous >= 0) {
      this.schedulePair(previous, right);
    }
    this.schedulePair(right, left);
    if (next >= 0) {
      this.schedulePair(left, next);
    }
    return true;
  }

  protected validateStructure(): true | string {
    const seen = new Set<number>();
    for (const id of this._order) {
      if (!this._items.has(id)) {
        return `order references missing object ${id}`;
      }
      if (seen.has(id)) {
        return `order contains object ${id} more than once`;
      }
      seen.add(id);
    }
    if (seen.size !== this._size) {
      return `order has ${seen.size} ids but size is ${this._size}`;
    }
    const expected = [...this._items.keys()].sort((left, right) =>
      this.compareIds(left, right));
    for (let index = 0; index < expected.length; index++) {
      if (expected[index] !== this._order[index]) {
        return `order is not sorted at position ${index}`;
      }
    }
    const expectedTimes = new Map<string, number>();
    for (let index = 0; index + 1 < this._order.length; index++) {
      const left = this._order[index] as number;
      const right = this._order[index + 1] as number;
      const key = pairKey(left, right);
      const time = this.pairTime(left, right);
      if (Number.isFinite(time)) {
        expectedTimes.set(key, time);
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
      void this._events.timeFor(key);
    }
    return true;
  }
}
