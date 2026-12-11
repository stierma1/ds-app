import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import {
  assertIntegerKey,
  readSerializedBits as readBits,
  resolveIntegerOptions,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";
import type { IntegerPriorityQueue as IntegerPriorityQueueContract } from "./types.ts";
import { VanEmdeBoasTree } from "./van-emde-boas.ts";

/**
 * Integer priority queue over `[0, 2^bits)`, backed by a van Emde Boas tree of
 * key counts. `push`, `pop`, and `peek` are `O(log log U)`; duplicates are
 * allowed and popped in ascending order. `decreaseKey(oldKey, newKey)` moves
 * one occurrence to a strictly smaller key.
 */
export class IntegerPriorityQueue
  extends ContainerBase<number>
  implements IntegerPriorityQueueContract {
  private readonly _bits: number;
  private readonly _universe: number;
  private readonly _counts: VanEmdeBoasTree<number>;

  /** O(1); `options.bits` must be an integer in `[1, 32]`. */
  constructor(options: IntegerOptions) {
    super();
    const resolved = resolveIntegerOptions(options);
    this._bits = resolved.bits;
    this._universe = resolved.universe;
    this._counts = new VanEmdeBoasTree<number>({ bits: resolved.bits });
  }

  /** O(n log log U): restores a serialized queue. */
  static deserialize(json: unknown): IntegerPriorityQueue {
    const record = parseSerialized(json, "IntegerPriorityQueue");
    const bits = readBits(record);
    const values = readArray(record, "values");
    const queue = new IntegerPriorityQueue({ bits });
    for (let index = 0; index < values.length; index++) {
      const value = readNumberValue(values[index], `values[${index}]`);
      if (!Number.isInteger(value) || value < 0 || value >= 2 ** bits) {
        throw new TypeError(`values[${index}] is not a valid integer key`);
      }
      queue.push(value);
    }
    return queue;
  }

  /** O(1): the word size fixed at construction. */
  get bits(): number {
    return this._bits;
  }

  /** O(1): exclusive upper bound `2^bits`. */
  get universe(): number {
    return this._universe;
  }

  /** O(log log U): inserts one occurrence. */
  push(value: number): void {
    assertIntegerKey(value, this._bits, "value");
    const count = this._counts.get(value) ?? 0;
    this._counts.set(value, count + 1);
    this._size++;
    this.touch();
  }

  /** O(log log U): removes and returns the minimum key. */
  pop(): number | undefined {
    const minimum = this._counts.min();
    if (minimum === undefined) {
      return undefined;
    }
    const [key, count] = minimum;
    if (count === 1) {
      this._counts.delete(key);
    } else {
      this._counts.set(key, count - 1);
    }
    this._size--;
    this.touch();
    return key;
  }

  /** O(1): the minimum key without removing it. */
  peek(): number | undefined {
    const minimum = this._counts.min();
    return minimum === undefined ? undefined : minimum[0];
  }

  /**
   * O(log log U): moves one occurrence of `oldKey` to `newKey`. Returns false
   * when `oldKey` is absent or `newKey` is not strictly smaller; a key that is
   * not an integer in `[0, 2^bits)` throws `RangeError`.
   */
  decreaseKey(oldKey: number, newKey: number): boolean {
    assertIntegerKey(oldKey, this._bits, "oldKey");
    assertIntegerKey(newKey, this._bits, "newKey");
    if (newKey >= oldKey || !this._counts.has(oldKey)) {
      return false;
    }
    const oldCount = this._counts.get(oldKey) as number;
    if (oldCount === 1) {
      this._counts.delete(oldKey);
    } else {
      this._counts.set(oldKey, oldCount - 1);
    }
    const newCount = this._counts.get(newKey) ?? 0;
    this._counts.set(newKey, newCount + 1);
    this.touch();
    return true;
  }

  /** O(n log log U): keys in ascending order, with duplicates. */
  override toArray(): number[] {
    const values: number[] = new Array(this._size);
    let index = 0;
    for (const [key, count] of this._counts.toArray()) {
      for (let occurrence = 0; occurrence < count; occurrence++) {
        values[index++] = key;
      }
    }
    return values;
  }

  /** O(n log log U): snapshot iterator; later mutations throw on the next step. */
  override [Symbol.iterator](): IterableIterator<number> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): removes every occurrence. */
  override clear(): void {
    if (this._size === 0) {
      this._counts.clear();
      return;
    }
    this._counts.clear();
    this._size = 0;
    this.touch();
  }

  /** O(n log log U): checks the count map and its sum. */
  override validate(): true | string {
    const check = this._counts.validate();
    if (check !== true) {
      return `count map: ${check}`;
    }
    let total = 0;
    for (const [key, count] of this._counts.toArray()) {
      if (!Number.isInteger(count) || count < 1) {
        return `count for key ${key} is not a positive integer`;
      }
      total += count;
      if (total > this._size) {
        return "counts exceed the queue size";
      }
    }
    if (total !== this._size) {
      return "counts do not sum to the queue size";
    }
    return true;
  }

  /** O(n): stable JSON payload; duplicate keys appear in sorted order. */
  override serialize(): string {
    return serializeRecord("IntegerPriorityQueue", {
      bits: this._bits,
      values: this.toArray(),
    });
  }
}
