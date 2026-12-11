import { parseSerialized } from "../core/index.ts";
import {
  IntegerMapBase,
  isValidIntegerKey,
  readIntegerEntries,
  readSerializedBits,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";
import { XFastTrie } from "./x-fast-trie.ts";

/**
 * A y-fast bucket of sorted keys. It is indexed in the x-fast trie under a
 * representative that is a lower boundary, not necessarily a stored key: every
 * key in the bucket is at least the representative and below the next bucket's
 * representative. The first bucket's representative is always `0`.
 */
class Bucket {
  keys: number[] = [];
}

/** First index whose key is at least `value`. */
function lowerBound(keys: readonly number[], value: number): number {
  let low = 0;
  let high = keys.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((keys[middle] as number) < value) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

/** First index whose key is greater than `value`. */
function upperBound(keys: readonly number[], value: number): number {
  let low = 0;
  let high = keys.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((keys[middle] as number) <= value) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

/**
 * y-fast trie over `[0, 2^bits)`: an x-fast trie over bucket representatives
 * plus sorted buckets of `Theta(bits)` keys. Representatives are lower
 * boundaries that change only when buckets split, merge, or rebalance, so the
 * `O(log U)` x-fast update is paid once per `Theta(bits)` bucket updates.
 * Lookups locate a bucket in expected `O(log log U)` and finish with a binary
 * search inside it; updates are expected `O(log log U)` amortized and space is
 * linear in the number of keys.
 */
export class YFastTrie<V = number>
  extends IntegerMapBase<V> {
  private readonly _index: XFastTrie<Bucket>;
  private readonly _targetBucketSize: number;
  private readonly _maxBucketSize: number;
  private readonly _minBucketSize: number;

  /** O(1); `options.bits` must be an integer in `[1, 32]`. */
  constructor(options: IntegerOptions) {
    super(options);
    this._index = new XFastTrie<Bucket>({ bits: this._bits });
    this._targetBucketSize = Math.max(2, this._bits);
    this._maxBucketSize = this._targetBucketSize * 2;
    this._minBucketSize = Math.max(1, this._targetBucketSize >>> 1);
  }

  /** Expected O(n log log U) for sorted input: restores a serialized trie. */
  static deserialize<V>(json: unknown): YFastTrie<V> {
    const record = parseSerialized(json, "YFastTrie");
    const bits = readSerializedBits(record);
    const entries = readIntegerEntries<V>(record, bits);
    const trie = new YFastTrie<V>({ bits });
    for (const [key, value] of entries) {
      trie.set(key, value);
    }
    return trie;
  }

  protected override get serializationType(): string {
    return "YFastTrie";
  }

  /**
   * Expected O(log log U): the bucket whose representative is the largest one
   * at most `key`. Because the first representative is `0`, every key has one
   * whenever the trie is non-empty.
   */
  private locate(key: number): { rep: number; bucket: Bucket } | undefined {
    const direct = this._index.get(key);
    if (direct !== undefined) {
      return { rep: key, bucket: direct };
    }
    const previous = this._index.predecessor(key);
    return previous === undefined
      ? undefined
      : { rep: previous[0], bucket: previous[1] };
  }

  protected override insertKey(key: number): void {
    const location = this.locate(key);
    if (location === undefined) {
      const bucket = new Bucket();
      bucket.keys.push(key);
      this._index.set(0, bucket);
      return;
    }
    const bucket = location.bucket;
    const position = lowerBound(bucket.keys, key);
    if (bucket.keys[position] === key) {
      return;
    }
    bucket.keys.splice(position, 0, key);
    if (bucket.keys.length > this._maxBucketSize) {
      this.splitBucket(bucket);
    }
  }

  protected override deleteKey(key: number): boolean {
    const location = this.locate(key);
    if (location === undefined) {
      return false;
    }
    const bucket = location.bucket;
    const position = lowerBound(bucket.keys, key);
    if (bucket.keys[position] !== key) {
      return false;
    }
    bucket.keys.splice(position, 1);
    if (bucket.keys.length < this._minBucketSize) {
      this.repairUnderflow(location.rep, bucket);
    }
    return true;
  }

  /**
   * Amortized O(1) x-fast updates: splits an overfull bucket in half; the right
   * half is indexed under its own minimum.
   */
  private splitBucket(bucket: Bucket): void {
    const middle = bucket.keys.length >>> 1;
    const right = new Bucket();
    right.keys = bucket.keys.splice(middle);
    this._index.set(right.keys[0] as number, right);
  }

  /**
   * Repairs a bucket below the minimum size. A lone bucket may shrink to one
   * key (and is dropped when empty). Otherwise it is joined with a neighbour:
   * the pair is merged when the result is at most `1.5 * target`, and evenly
   * redistributed otherwise, so every resulting bucket is `Omega(bits)` keys
   * away from both thresholds and the x-fast updates amortize to O(1).
   */
  private repairUnderflow(rep: number, bucket: Bucket): void {
    const next = this._index.successor(rep);
    let left: Bucket;
    let rightRep: number;
    let right: Bucket;
    if (next !== undefined) {
      left = bucket;
      rightRep = next[0];
      right = next[1];
    } else {
      const previous = this._index.predecessor(rep);
      if (previous === undefined) {
        if (bucket.keys.length === 0) {
          this._index.delete(rep);
        }
        return;
      }
      left = previous[1];
      rightRep = rep;
      right = bucket;
    }
    const combined = left.keys.length + right.keys.length;
    const mergeLimit = this._targetBucketSize + (this._targetBucketSize >>> 1);
    if (combined <= mergeLimit) {
      for (const key of right.keys) {
        left.keys.push(key);
      }
      this._index.delete(rightRep);
      return;
    }
    const all = left.keys.concat(right.keys);
    const middle = all.length >>> 1;
    left.keys = all.slice(0, middle);
    right.keys = all.slice(middle);
    const newRightRep = right.keys[0] as number;
    if (newRightRep !== rightRep) {
      this._index.delete(rightRep);
      this._index.set(newRightRep, right);
    }
  }

  protected override minKey(): number | undefined {
    const first = this._index.min();
    return first === undefined ? undefined : first[1].keys[0];
  }

  protected override maxKey(): number | undefined {
    const last = this._index.max();
    if (last === undefined) {
      return undefined;
    }
    const keys = last[1].keys;
    return keys[keys.length - 1];
  }

  protected override predecessorKey(key: number): number | undefined {
    const location = this.locate(key);
    if (location === undefined) {
      return undefined;
    }
    const keys = location.bucket.keys;
    const position = lowerBound(keys, key);
    if (position > 0) {
      return keys[position - 1];
    }
    const previous = this._index.predecessor(location.rep);
    if (previous === undefined) {
      return undefined;
    }
    const previousKeys = previous[1].keys;
    return previousKeys[previousKeys.length - 1];
  }

  protected override successorKey(key: number): number | undefined {
    const location = this.locate(key);
    if (location === undefined) {
      return undefined;
    }
    const keys = location.bucket.keys;
    const position = upperBound(keys, key);
    if (position < keys.length) {
      return keys[position];
    }
    const next = this._index.successor(location.rep);
    return next === undefined ? undefined : next[1].keys[0];
  }

  protected override collectKeys(limit: number): number[] {
    const keys: number[] = [];
    for (const [, bucket] of this._index.toArray()) {
      for (const key of bucket.keys) {
        if (keys.length >= limit) {
          return keys;
        }
        keys.push(key);
      }
    }
    return keys;
  }

  protected override clearStructure(): void {
    this._index.clear();
  }

  protected override validateStructure(): true | string {
    const indexCheck = this._index.validate();
    if (indexCheck !== true) {
      return `representative index: ${indexCheck}`;
    }
    const buckets = this._index.toArray();
    const seen = new Set<number>();
    let previousKey = -1;
    for (let index = 0; index < buckets.length; index++) {
      const [rep, bucket] = buckets[index] as [number, Bucket];
      const keys = bucket.keys;
      if (keys.length === 0) {
        return "y-fast trie stores an empty bucket";
      }
      if (keys.length > this._maxBucketSize) {
        return "y-fast trie bucket exceeds its maximum size";
      }
      if (buckets.length > 1 && keys.length < this._minBucketSize) {
        return "y-fast trie bucket is below its minimum size";
      }
      if (!isValidIntegerKey(rep, this._bits)) {
        return "y-fast trie representative is outside the universe";
      }
      if (index === 0 && rep !== 0) {
        return "y-fast trie first representative is not 0";
      }
      if (rep > (keys[0] as number) || rep <= previousKey) {
        return "y-fast trie representative does not separate its bucket";
      }
      for (const key of keys) {
        if (!isValidIntegerKey(key, this._bits)) {
          return "y-fast trie bucket key is outside the universe";
        }
        if (key <= previousKey) {
          return "y-fast trie buckets are not globally sorted";
        }
        previousKey = key;
        if (!this._values.has(key)) {
          return "y-fast trie bucket key has no value";
        }
        if (seen.has(key)) {
          return "y-fast trie stores a duplicate key";
        }
        seen.add(key);
      }
    }
    if (seen.size !== this._values.size) {
      return "y-fast trie buckets do not cover the value map";
    }
    if (this._index.size !== buckets.length) {
      return "y-fast trie representative count is inconsistent";
    }
    return true;
  }
}
