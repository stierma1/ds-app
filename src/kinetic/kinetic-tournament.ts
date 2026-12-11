import { KineticBase } from "./base.ts";
import type { KineticItem } from "./base.ts";
import type { KineticEvent } from "./event-queue.ts";
import type {
  KineticMaximum,
  KineticOptions,
} from "./types.ts";

interface TournamentEvent {
  readonly node: number;
}

function nodeKey(node: number): string {
  return `t:${node}`;
}

/**
 * Kinetic tournament. A complete binary bracket holds the current maximum at
 * the root; each internal node carries a certificate comparing the winners of
 * its two children. A failure re-plays the affected root-to-leaf path.
 *
 * The maximum is taken along coordinate 0, with ties broken by ascending id in
 * the right-limit sense (an object with a larger position, or an identical
 * trajectory and a larger id, wins).
 */
export class KineticTournament<T>
  extends KineticBase<T, TournamentEvent>
  implements KineticMaximum<T>
{
  private _tree: number[] = [-1, -1];
  private _base = 1;
  private _capacity = 1;
  private _nextLeaf = 0;
  private readonly _leafOf = new Map<number, number>();
  private readonly _freeLeaves: number[] = [];

  constructor(options: KineticOptions) {
    super(options);
  }

  /** Exact right-limit comparison along coordinate 0, ties by id. */
  private compareIds(left: number, right: number): number {
    return this.compareAlongFirst(left, right);
  }

  /** O(1): id of the current maximum, or `undefined`. */
  max(): number | undefined {
    const winner = this._tree[1];
    return winner === undefined || winner < 0 ? undefined : winner;
  }

  private ensureCapacity(): void {
    if (this._freeLeaves.length > 0 || this._nextLeaf < this._capacity) {
      return;
    }
    this.relayout(this._capacity * 2);
  }

  /**
   * Halves the bracket once at most a quarter of its leaves are live, so space
   * stays O(n) after deletions; the O(n) relayout is amortized over the
   * deletions that emptied the leaves.
   */
  private shrinkIfSparse(): void {
    if (this._capacity > 1 && this._size * 4 <= this._capacity) {
      this.relayout(Math.max(1, this._capacity / 2));
    }
  }

  /** Lays the live objects out on the first leaves of a fresh bracket. */
  private relayout(capacity: number): void {
    const base = capacity;
    const tree = new Array<number>(base * 2).fill(-1);
    const items = [...this._leafOf.keys()];
    this._leafOf.clear();
    for (let index = 0; index < items.length; index++) {
      const leaf = base + index;
      tree[leaf] = items[index] as number;
      this._leafOf.set(items[index] as number, leaf);
    }
    this._tree = tree;
    this._base = base;
    this._capacity = base;
    this._nextLeaf = items.length;
    this._freeLeaves.length = 0;
    this._events.clear();
    for (let node = base - 1; node >= 1; node--) {
      this.refresh(node);
    }
  }

  private takeLeaf(): number {
    if (this._freeLeaves.length > 0) {
      return this._freeLeaves.pop() as number;
    }
    const leaf = this._base + this._nextLeaf;
    this._nextLeaf++;
    return leaf;
  }

  private pairTime(challenger: number, winner: number): number {
    return this.overtakeTime(challenger, winner);
  }

  /** Recomputes one node's winner and certificate from its children. */
  private refresh(node: number): void {
    if (node < 1 || node >= this._base) {
      return;
    }
    const key = nodeKey(node);
    const left = this._tree[node * 2] ?? -1;
    const right = this._tree[node * 2 + 1] ?? -1;
    if (left < 0 && right < 0) {
      this._events.cancel(key);
      this._tree[node] = -1;
      return;
    }
    if (left < 0) {
      this._events.cancel(key);
      this._tree[node] = right;
      return;
    }
    if (right < 0) {
      this._events.cancel(key);
      this._tree[node] = left;
      return;
    }
    const winner = this.compareIds(left, right) >= 0 ? left : right;
    const challenger = winner === left ? right : left;
    this._tree[node] = winner;
    const time = this.pairTime(challenger, winner);
    if (Number.isFinite(time)) {
      this._events.schedule(key, time, { node }, node);
    } else {
      this._events.cancel(key);
    }
  }

  private refreshPath(leaf: number): void {
    for (let node = leaf >> 1; node >= 1; node >>= 1) {
      this.refresh(node);
    }
  }

  protected onInsert(id: number): void {
    this.ensureCapacity();
    const leaf = this.takeLeaf();
    this._tree[leaf] = id;
    this._leafOf.set(id, leaf);
    this.refreshPath(leaf);
  }

  protected onDelete(item: KineticItem<T>): void {
    const leaf = this._leafOf.get(item.id);
    if (leaf === undefined) {
      throw new Error("object is missing from the tournament");
    }
    this._tree[leaf] = -1;
    this._leafOf.delete(item.id);
    this._freeLeaves.push(leaf);
    this.refreshPath(leaf);
    this.shrinkIfSparse();
  }

  protected onSetTrajectory(item: KineticItem<T>): void {
    const leaf = this._leafOf.get(item.id);
    if (leaf === undefined) {
      throw new Error("object is missing from the tournament");
    }
    this.refreshPath(leaf);
  }

  protected processEvent(event: KineticEvent<TournamentEvent>): boolean {
    const node = event.data.node;
    if (node < 1 || node >= this._base) {
      return false;
    }
    const left = this._tree[node * 2] ?? -1;
    const right = this._tree[node * 2 + 1] ?? -1;
    if (left < 0 || right < 0) {
      this.refresh(node);
      return false;
    }
    const previous = this._tree[node] ?? -1;
    const winner = this.compareIds(left, right) >= 0 ? left : right;
    if (winner === previous) {
      this.refresh(node);
      return false;
    }
    this._tree[node] = winner;
    this.refresh(node);
    for (let ancestor = node >> 1; ancestor >= 1; ancestor >>= 1) {
      this.refresh(ancestor);
    }
    return true;
  }

  protected validateStructure(): true | string {
    if (this._leafOf.size !== this._size) {
      return `tournament holds ${this._leafOf.size} leaves but size is ${this._size}`;
    }
    for (const [id, leaf] of this._leafOf) {
      if (leaf < this._base || leaf >= this._base + this._capacity) {
        return `object ${id} has an out-of-range leaf`;
      }
      if (this._tree[leaf] !== id) {
        return `object ${id} is not stored at its leaf`;
      }
    }
    for (let leaf = this._base; leaf < this._base + this._capacity; leaf++) {
      const id = this._tree[leaf] ?? -1;
      if (id >= 0 && this._leafOf.get(id) !== leaf) {
        return `leaf ${leaf} holds unregistered object ${id}`;
      }
    }
    if (this._tree.length !== this._base * 2) {
      return `tournament array has ${this._tree.length} slots for base ${this._base}`;
    }
    const expected = new Array<number>(this._tree.length).fill(-1);
    for (let leaf = this._base; leaf < this._base + this._capacity; leaf++) {
      expected[leaf] = this._tree[leaf] ?? -1;
    }
    for (let node = this._base - 1; node >= 1; node--) {
      const left = expected[node * 2] ?? -1;
      const right = expected[node * 2 + 1] ?? -1;
      if (left < 0) {
        expected[node] = right;
      } else if (right < 0) {
        expected[node] = left;
      } else {
        expected[node] = this.compareIds(left, right) >= 0 ? left : right;
      }
    }
    for (let node = 1; node < this._base; node++) {
      if ((this._tree[node] ?? -1) !== expected[node]) {
        return `tournament winner is wrong at node ${node}`;
      }
    }
    const expectedTimes = new Map<string, number>();
    for (let node = 1; node < this._base; node++) {
      const left = expected[node * 2] ?? -1;
      const right = expected[node * 2 + 1] ?? -1;
      if (left < 0 || right < 0) {
        continue;
      }
      const winner = this.compareIds(left, right) >= 0 ? left : right;
      const challenger = winner === left ? right : left;
      const time = this.pairTime(challenger, winner);
      if (Number.isFinite(time)) {
        expectedTimes.set(nodeKey(node), time);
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
