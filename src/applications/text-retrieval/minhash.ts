import { hashString, HashMap, mix32 } from "../../hash-tables/index.ts";
import { tokenize } from "./tokenization.ts";
import type {
  MinHashLSHOptions,
  TokenizeOptions,
} from "./types.ts";

function toSet<T>(value: ReadonlySet<T> | Iterable<T>): ReadonlySet<T> {
  if (
    value !== null &&
    typeof value === "object" &&
    typeof (value as ReadonlySet<T>).has === "function" &&
    typeof (value as ReadonlySet<T>).size === "number"
  ) {
    return value as ReadonlySet<T>;
  }
  if (value === null || typeof value !== "object") {
    throw new TypeError("expected a set or iterable");
  }
  const iterator = (value as Iterable<T>)[Symbol.iterator];
  if (typeof iterator !== "function") {
    throw new TypeError("expected a set or iterable");
  }
  return new Set<T>(value as Iterable<T>);
}

/**
 * O(input size): unique word shingles of width `width`.
 *
 * A string is tokenized with {@link tokenize} first; an array is used as already-analyzed tokens.
 * Documents shorter than `width` produce one shingle containing all their tokens. Shingles are
 * returned in first-seen order without duplicates.
 */
export function shingles(
  input: string | readonly string[],
  width = 5,
  options?: TokenizeOptions,
): string[] {
  if (!Number.isInteger(width) || width < 1) {
    throw new RangeError("shingle width must be a positive integer");
  }
  let tokens: readonly string[];
  if (typeof input === "string") {
    tokens = tokenize(input, options);
  } else {
    if (input === null || typeof input !== "object") {
      throw new TypeError("shingles input must be a string or token array");
    }
    const list: string[] = [];
    for (const token of input) {
      if (typeof token !== "string") {
        throw new TypeError("shingle tokens must be strings");
      }
      if (token.length > 0) {
        list.push(token);
      }
    }
    tokens = list;
  }
  if (tokens.length === 0) {
    return [];
  }
  const effectiveWidth = Math.min(width, tokens.length);
  const seen = new Set<string>();
  const result: string[] = [];
  for (
    let start = 0;
    start + effectiveWidth <= tokens.length;
    start++
  ) {
    const shingle = tokens.slice(start, start + effectiveWidth).join(" ");
    if (!seen.has(shingle)) {
      seen.add(shingle);
      result.push(shingle);
    }
  }
  return result;
}

/** O(min(|A|, |B|)): exact Jaccard similarity `|A ∩ B| / |A ∪ B|`; two empty sets score 1. */
export function jaccardSimilarity<T>(
  left: ReadonlySet<T> | Iterable<T>,
  right: ReadonlySet<T> | Iterable<T>,
): number {
  const a = toSet(left);
  const b = toSet(right);
  if (a.size === 0 && b.size === 0) {
    return 1;
  }
  const smaller = a.size <= b.size ? a : b;
  const larger = a.size <= b.size ? b : a;
  let intersection = 0;
  for (const value of smaller) {
    if (larger.has(value)) {
      intersection++;
    }
  }
  const union = a.size + b.size - intersection;
  return union === 0 ? 1 : intersection / union;
}

function baseHash(value: string | number, index: number): number {
  if (typeof value === "string") {
    return hashString(value);
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`shingle ${index} must be a string or finite number`);
  }
  return value >>> 0;
}

/**
 * O(signature length · shingles): minhash signature with `hashCount` deterministic hash functions.
 * Each slot is the minimum 32-bit hash over the shingle set under one seeded mixing function. An
 * empty shingle set produces a signature of `0xffffffff` values.
 */
export function minhashSignature(
  shingleValues: Iterable<string | number>,
  hashCount: number,
  seed = 0x51ed270b,
): Uint32Array {
  if (!Number.isInteger(hashCount) || hashCount < 1) {
    throw new RangeError("hashCount must be a positive integer");
  }
  if (typeof seed !== "number" || !Number.isFinite(seed)) {
    throw new TypeError("seed must be a finite number");
  }
  const unique = new Set<number>();
  let index = 0;
  for (const value of shingleValues) {
    unique.add(baseHash(value, index++));
  }
  const signature = new Uint32Array(hashCount);
  if (unique.size === 0) {
    signature.fill(0xffff_ffff);
    return signature;
  }
  const baseSeed = seed >>> 0;
  for (let slot = 0; slot < hashCount; slot++) {
    const slotSeed = (baseSeed + Math.imul(slot + 1, 0x9e3779b1)) >>> 0;
    let minimum = 0xffff_ffff;
    for (const hash of unique) {
      const mixed = mix32((hash ^ slotSeed) >>> 0);
      if (mixed < minimum) {
        minimum = mixed;
      }
    }
    signature[slot] = minimum;
  }
  return signature;
}

/** O(signature length): fraction of equal signature slots, the minhash Jaccard estimate. */
export function minhashSimilarity(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): number {
  if (left === null || right === null || typeof left !== "object" || typeof right !== "object") {
    throw new TypeError("signatures must be arrays or typed arrays");
  }
  if (left.length !== right.length) {
    throw new RangeError("signatures must have the same length");
  }
  if (left.length === 0) {
    return 1;
  }
  let matches = 0;
  for (let index = 0; index < left.length; index++) {
    if ((left[index] as number) === (right[index] as number)) {
      matches++;
    }
  }
  return matches / left.length;
}

function bandBucketKey(
  signature: Uint32Array,
  band: number,
  rows: number,
): string {
  const start = band * rows;
  let key = "";
  for (let row = 0; row < rows; row++) {
    if (row > 0) {
      key += ",";
    }
    key += signature[start + row] as number;
  }
  return key;
}

function readSignature(
  signature: ArrayLike<number>,
  expectedLength: number,
): Uint32Array {
  if (
    signature === null ||
    typeof signature !== "object" ||
    typeof signature.length !== "number" ||
    !Number.isInteger(signature.length)
  ) {
    throw new TypeError("signature must be an array or typed array");
  }
  if (signature.length !== expectedLength) {
    throw new RangeError(
      `signature must have length ${expectedLength}, got ${signature.length}`,
    );
  }
  const copy = new Uint32Array(expectedLength);
  for (let index = 0; index < expectedLength; index++) {
    const value = signature[index] as number;
    if (
      typeof value !== "number" || !Number.isInteger(value) || value < 0 ||
      value > 0xffff_ffff
    ) {
      throw new RangeError(
        `signature[${index}] must be an unsigned 32-bit integer`,
      );
    }
    copy[index] = value;
  }
  return copy;
}

/**
 * Banded locality-sensitive hash index over minhash signatures. Each band hashes its `rows`-slot
 * slice into a Part 8 `HashMap`, so two signatures become candidates when at least one band is
 * identical. Insertion and candidate enumeration are deterministic and preserve insertion order.
 */
export class MinHashLSH<T = number> {
  readonly bands: number;
  readonly rows: number;
  readonly signatureLength: number;
  private readonly tables: Array<HashMap<string, T[]>>;
  private readonly keys: T[] = [];
  private readonly signatures: Uint32Array[] = [];
  private readonly indexByKey = new Map<T, number>();

  constructor(options: MinHashLSHOptions | number = {}) {
    const raw = typeof options === "number" ? { bands: options } : options;
    if (
      raw === null || typeof raw !== "object" || Array.isArray(raw)
    ) {
      throw new TypeError("MinHashLSH options must be an object");
    }
    const bands = raw.bands ?? 20;
    const rows = raw.rows ?? 5;
    if (!Number.isInteger(bands) || bands < 1) {
      throw new RangeError("bands must be a positive integer");
    }
    if (!Number.isInteger(rows) || rows < 1) {
      throw new RangeError("rows must be a positive integer");
    }
    this.bands = bands;
    this.rows = rows;
    this.signatureLength = bands * rows;
    this.tables = [];
    for (let band = 0; band < bands; band++) {
      this.tables.push(new HashMap<string, T[]>());
    }
  }

  /** O(1): number of inserted entries. */
  get size(): number {
    return this.keys.length;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this.keys.length === 0;
  }

  /** O(bands): inserts an entry; a duplicate key or malformed signature throws. */
  insert(key: T, signature: ArrayLike<number>): this {
    if (this.indexByKey.has(key)) {
      throw new RangeError("duplicate MinHashLSH key");
    }
    const copy = readSignature(signature, this.signatureLength);
    const index = this.keys.length;
    this.keys.push(key);
    this.signatures.push(copy);
    this.indexByKey.set(key, index);
    for (let band = 0; band < this.bands; band++) {
      const bucketKey = bandBucketKey(copy, band, this.rows);
      const table = this.tables[band] as HashMap<string, T[]>;
      const bucket = table.get(bucketKey);
      if (bucket === undefined) {
        table.set(bucketKey, [key]);
      } else {
        bucket.push(key);
      }
    }
    return this;
  }

  /** O(bands + candidates): keys sharing at least one band bucket with the signature. */
  query(signature: ArrayLike<number>): T[] {
    const copy = readSignature(signature, this.signatureLength);
    const found = new Set<number>();
    for (let band = 0; band < this.bands; band++) {
      const bucketKey = bandBucketKey(copy, band, this.rows);
      const bucket = (this.tables[band] as HashMap<string, T[]>).get(bucketKey);
      if (bucket === undefined) {
        continue;
      }
      for (const key of bucket) {
        const index = this.indexByKey.get(key);
        if (index !== undefined) {
          found.add(index);
        }
      }
    }
    return [...found].sort((left, right) => left - right).map((index) =>
      this.keys[index] as T
    );
  }

  /** O(bands·bucket pairs): unique candidate key pairs in insertion order. */
  candidatePairs(): Array<[T, T]> {
    const pairs = new Map<string, readonly [number, number]>();
    for (let band = 0; band < this.bands; band++) {
      const table = this.tables[band] as HashMap<string, T[]>;
      for (const [, bucket] of table.toArray()) {
        for (let i = 0; i < bucket.length; i++) {
          const leftIndex = this.indexByKey.get(bucket[i] as T) as number;
          for (let j = i + 1; j < bucket.length; j++) {
            const rightIndex = this.indexByKey.get(bucket[j] as T) as number;
            const low = Math.min(leftIndex, rightIndex);
            const high = Math.max(leftIndex, rightIndex);
            const pairKey = `${low}:${high}`;
            if (!pairs.has(pairKey)) {
              pairs.set(pairKey, [low, high]);
            }
          }
        }
      }
    }
    return [...pairs.values()]
      .sort((left, right) => left[0] - right[0] || left[1] - right[1])
      .map(([low, high]) => [this.keys[low] as T, this.keys[high] as T]);
  }

  /** O(1) plus table allocation: discards all entries. */
  clear(): void {
    for (const table of this.tables) {
      table.clear();
    }
    this.keys.length = 0;
    this.signatures.length = 0;
    this.indexByKey.clear();
  }

  /** O(bands · entries): checks that every bucket key agrees with its signatures. */
  validate(): true | string {
    if (this.tables.length !== this.bands) {
      return "band table count does not match bands";
    }
    if (this.signatureLength !== this.bands * this.rows) {
      return "signature length does not match bands * rows";
    }
    if (this.keys.length !== this.signatures.length) {
      return "key and signature counts differ";
    }
    if (this.indexByKey.size !== this.keys.length) {
      return "key index size does not match entries";
    }
    for (let band = 0; band < this.bands; band++) {
      const table = this.tables[band] as HashMap<string, T[]>;
      const status = table.validate();
      if (status !== true) {
        return `band ${band}: ${status}`;
      }
      const seen = new Set<T>();
      for (const [bucketKey, bucket] of table.toArray()) {
        if (bucket.length === 0) {
          return `band ${band} has an empty bucket`;
        }
        for (const key of bucket) {
          const index = this.indexByKey.get(key);
          if (index === undefined) {
            return `band ${band} holds an unknown key`;
          }
          if (seen.has(key)) {
            return `band ${band} holds a duplicate key`;
          }
          seen.add(key);
          const expected = bandBucketKey(
            this.signatures[index] as Uint32Array,
            band,
            this.rows,
          );
          if (expected !== bucketKey) {
            return `band ${band} key ${bucketKey} disagrees with its signature`;
          }
        }
      }
      if (seen.size !== this.keys.length) {
        return `band ${band} is missing entries`;
      }
    }
    return true;
  }
}
