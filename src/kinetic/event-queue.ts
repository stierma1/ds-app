/**
 * A min-heap of certificate failure events keyed by time. Entries are never
 * removed from the heap eagerly; each certificate key carries a monotonically
 * increasing token, so rescheduling or cancelling a certificate invalidates any
 * older heap entry for the same key. The heap is only the search structure —
 * `pending` is derived from the live token table, so it counts current
 * certificates rather than stale heap entries. Once stale entries outnumber
 * live ones the heap is rebuilt from the live entries, so space stays
 * O(pending) and the O(heap) rebuild is amortized over the stale pushes.
 */
export interface KineticEvent<T> {
  readonly time: number;
  readonly key: string;
  readonly token: number;
  readonly tie: number;
  readonly data: T;
}

export class EventQueue<T> {
  private readonly _heap: KineticEvent<T>[] = [];
  private readonly _tokens = new Map<string, number>();
  private readonly _pending = new Map<string, number>();
  private _sequence = 0;

  /** Number of certificates currently scheduled for a finite time. */
  get pending(): number {
    return this._pending.size;
  }

  /** Scheduled time for a key, or `undefined` when it has no finite event. */
  timeFor(key: string): number | undefined {
    return this._pending.get(key);
  }

  /** Keys with a finite scheduled event. */
  keys(): IterableIterator<string> {
    return this._pending.keys();
  }

  /**
   * Schedules `key` for `time`. A non-finite time cancels the certificate. Any
   * previous event for the key becomes stale immediately.
   */
  schedule(key: string, time: number, data: T, tie = 0): void {
    const token = (this._tokens.get(key) ?? 0) + 1;
    this._tokens.set(key, token);
    if (!Number.isFinite(time)) {
      this._pending.delete(key);
      return;
    }
    this._pending.set(key, time);
    const event: KineticEvent<T> = { time, key, token, tie, data };
    this.push(event);
    this.compactIfSparse();
  }

  /** Cancels any scheduled event for `key`. */
  cancel(key: string): void {
    const token = this._tokens.get(key);
    if (token === undefined || !this._pending.has(key)) {
      // No live event; any heap entry for the key is already stale.
      return;
    }
    this._tokens.set(key, token + 1);
    this._pending.delete(key);
    this.compactIfSparse();
  }

  private isLive(event: KineticEvent<T>): boolean {
    return (
      this._tokens.get(event.key) === event.token &&
      this._pending.get(event.key) === event.time
    );
  }

  /** Rebuilds the heap from live entries once stale ones dominate. */
  private compactIfSparse(): void {
    if (this._heap.length <= 2 * this._pending.size + 32) {
      return;
    }
    const live = this._heap.filter((event) => this.isLive(event));
    this._heap.length = 0;
    for (const event of live) {
      this.push(event);
    }
    // Every remaining heap entry is live, so tokens of keys without a pending
    // event can be forgotten without reviving a stale entry.
    for (const key of [...this._tokens.keys()]) {
      if (!this._pending.has(key)) {
        this._tokens.delete(key);
      }
    }
  }

  /** Earliest live event without removing it. */
  peek(): KineticEvent<T> | undefined {
    while (this._heap.length > 0) {
      const top = this._heap[0] as KineticEvent<T>;
      if (
        this._tokens.get(top.key) === top.token &&
        this._pending.has(top.key)
      ) {
        return top;
      }
      this.popHeap();
    }
    return undefined;
  }

  /** Removes and returns the earliest live event. */
  pop(): KineticEvent<T> | undefined {
    const top = this.peek();
    if (top === undefined) {
      return undefined;
    }
    this.popHeap();
    this._pending.delete(top.key);
    return top;
  }

  /** Drops every scheduled certificate and heap entry. */
  clear(): void {
    this._heap.length = 0;
    this._tokens.clear();
    this._pending.clear();
    this._sequence = 0;
  }

  private push(event: KineticEvent<T>): void {
    const heap = this._heap;
    heap.push(event);
    let index = heap.length - 1;
    while (index > 0) {
      const parent = (index - 1) >> 1;
      if (!this.before(heap[index] as KineticEvent<T>, heap[parent] as KineticEvent<T>)) {
        break;
      }
      this.swap(index, parent);
      index = parent;
    }
  }

  private popHeap(): void {
    const heap = this._heap;
    const last = heap.pop();
    if (heap.length === 0 || last === undefined) {
      return;
    }
    heap[0] = last;
    let index = 0;
    for (;;) {
      const left = index * 2 + 1;
      const right = left + 1;
      let smallest = index;
      if (
        left < heap.length &&
        this.before(heap[left] as KineticEvent<T>, heap[smallest] as KineticEvent<T>)
      ) {
        smallest = left;
      }
      if (
        right < heap.length &&
        this.before(heap[right] as KineticEvent<T>, heap[smallest] as KineticEvent<T>)
      ) {
        smallest = right;
      }
      if (smallest === index) {
        break;
      }
      this.swap(index, smallest);
      index = smallest;
    }
  }

  private before(left: KineticEvent<T>, right: KineticEvent<T>): boolean {
    if (left.time !== right.time) {
      return left.time < right.time;
    }
    if (left.tie !== right.tie) {
      return left.tie < right.tie;
    }
    if (left.key !== right.key) {
      return left.key < right.key;
    }
    return left.token < right.token;
  }

  private swap(left: number, right: number): void {
    const heap = this._heap;
    const temporary = heap[left] as KineticEvent<T>;
    heap[left] = heap[right] as KineticEvent<T>;
    heap[right] = temporary;
  }

  /** Monotonic schedule counter, exposed for deterministic tie-breaking. */
  nextSequence(): number {
    return this._sequence++;
  }
}
