import { parseSerialized } from "../core/index.ts";
import {
  IntegerMapBase,
  isValidIntegerKey,
  readIntegerEntries,
  readSerializedBits,
} from "./common.ts";
import type { IntegerOptions } from "./types.ts";
import { XFastTrie } from "./x-fast-trie.ts";

/** A y-fast bucket, sorted by key; its representative is `keys[0]`. */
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
 * plus sorted buckets of `Theta(bits)` keys. Lookups locate a bucket in
 * expected `O(log log U)` and finish with a binary search inside it; bucket
 * splits and merges keep updates expected `O(log log U)` amortized and space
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

  /** O(n log log U): restores a serialized trie. */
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

  /** Expected O(log log U): the bucket whose representative is closest below `key`. */
  private locate(key: number): { rep: number; bucket: Bucket } | undefined {
    const direct = this._index.get(key);
    if (direct !== undefined) {
      return { rep: key, bucket: direct };
    }
    const previous = this._index.predecessor(key);
    if (previous !== undefined) {
      return { rep: previous[0], bucket: previous[1] };
    }
    const first = this._index.min();
    if (first !== undefined) {
      return { rep: first[0], bucket: first[1] };
    }
    return undefined;
  }

  protected override insertKey(key: number): void {
    const location = this.locate(key);
    if (location === undefined) {
      const bucket = new Bucket();
      bucket.keys.push(key);
      this._index.set(key, bucket);
      return;
    }
    const bucket = location.bucket;
    const position = lowerBound(bucket.keys, key);
    if (bucket.keys[position] === key) {
      return;
    }
    bucket.keys.splice(position, 0, key);
    if (position === 0) {
      this._index.delete(location.rep);
      this._index.set(key, bucket);
    }
    if (bucket.keys.length > this._maxBucketSize) {
      this.splitBucket(bucket.keys[0] as number, bucket);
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
    const oldRep = bucket.keys[0] as number;
    bucket.keys.splice(position, 1);
    if (bucket.keys.length === 0) {
      this._index.delete(oldRep);
      return true;
    }
    const newRep = bucket.keys[0] as number;
    if (newRep !== oldRep) {
      this._index.delete(oldRep);
      this._index.set(newRep, bucket);
    }
    if (bucket.keys.length < this._minBucketSize) {
      this.mergeBucket(bucket);
    }
    return true;
  }

  /** Splits an overfull bucket in half under two representatives. */
  private splitBucket(rep: number, bucket: Bucket): void {
    const middle = bucket.keys.length >>> 1;
    const rightKeys = bucket.keys.splice(middle);
    const right = new Bucket();
    right.keys = rightKeys;
    this._index.delete(rep);
    this._index.set(bucket.keys[0] as number, bucket);
    this._index.set(right.keys[0] as number, right);
  }

  /** Merges an underfull bucket with a neighbour when the result fits a bucket. */
  private mergeBucket(bucket: Bucket): void {
    const rep = bucket.keys[0] as number;
    const next = this._index.successor(rep);
    if (
      next !== undefined &&
      next[1].keys.length + bucket.keys.length <= this._maxBucketSize
    ) {
      const nextRep = next[0];
      const nextBucket = next[1];
      this._index.delete(rep);
      this._index.delete(nextRep);
      bucket.keys.push(...nextBucket.keys);
      this._index.set(bucket.keys[0] as number, bucket);
      return;
    }
    const previous = this._index.predecessor(rep);
    if (
      previous !== undefined &&
      previous[1].keys.length + bucket.keys.length <= this._maxBucketSize
    ) {
      const previousRep = previous[0];
      const previousBucket = previous[1];
      this._index.delete(previousRep);
      this._index.delete(rep);
      previousBucket.keys.push(...bucket.keys);
      this._index.set(previousBucket.keys[0] as number, previousBucket);
    }
  }

  protected override minKey(): number | undefined {
    const first = this._index.min();
    return first === undefined ? undefined : first[0];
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
      if (rep !== keys[0]) {
        return "y-fast trie representative is not the bucket minimum";
      }
      if (!isValidIntegerKey(rep, this._bits)) {
        return "y-fast trie representative is outside the universe";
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
