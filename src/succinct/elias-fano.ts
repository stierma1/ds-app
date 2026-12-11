import {
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { RankSelectBitVector } from "./bit-vector.ts";
import { rebuildFromPayload } from "./payload.ts";

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { length?: unknown }).length === "number"
  );
}

const MAX_UNIVERSE = 0x1_0000_0000;

/**
 * Elias-Fano encoding of a static strictly increasing sequence of non-negative
 * integers. Values are split into a unary high part stored in a
 * {@link RankSelectBitVector} and a fixed-width low part packed into words:
 *
 * - `get(i)` is O(1) (`select` on the high bit vector plus a packed-low read),
 * - `select(k)` is O(1),
 * - `rank(x)` and `lowerBound(x)` are O(log(U/m)): the high part locates the bucket
 *   of `x` in O(1) and only that bucket (at most `2^l` values) is binary-searched, and
 * - space is `m log(U/m) + 2m + o(m)` bits, reported by {@link bitSize}: with
 *   `l = floor(log2(U/m))` the low part is `m l` bits and the high part at most
 *   `m + U / 2^l` bits, which together never exceed `m log(U/m) + 2m`; the `o(m)` term
 *   is the high bit vector's rank/select directory.
 *
 * Values must fit in an unsigned 32-bit integer. `universe` defaults to
 * `last + 1` and must be strictly greater than every value.
 */
export class EliasFanoSequence {
  private readonly _length: number;
  private readonly _universe: number;
  private readonly _lowBits: number;
  private readonly _scale: number;
  private readonly _mask: number;
  private readonly _highLength: number;
  private readonly _high: RankSelectBitVector;
  private readonly _lowValues: Uint32Array;

  private constructor(
    length: number,
    universe: number,
    lowBits: number,
    high: RankSelectBitVector,
    highLength: number,
    lowValues: Uint32Array,
  ) {
    this._length = length;
    this._universe = universe;
    this._lowBits = lowBits;
    this._scale = 2 ** lowBits;
    this._mask = lowBits === 0 ? 0 : this._scale - 1;
    this._high = high;
    this._highLength = highLength;
    this._lowValues = lowValues;
  }

  /** O(m + U/2^l) = O(m): builds the encoding; the input must be strictly increasing. */
  static fromSequence(
    sequence: ArrayLike<number> | Iterable<number>,
    universe?: number,
  ): EliasFanoSequence {
    const values: number[] = [];
    if (isArrayLike(sequence)) {
      for (let index = 0; index < sequence.length; index++) {
        values.push(sequence[index] as number);
      }
    } else {
      for (const value of sequence) {
        values.push(value);
      }
    }
    for (let index = 0; index < values.length; index++) {
      const value = values[index] as number;
      assertInteger(value, `values[${index}]`);
      if (value < 0 || value >= MAX_UNIVERSE) {
        throw new RangeError("Elias-Fano values must fit in an unsigned 32-bit integer");
      }
      if (index > 0 && value <= (values[index - 1] as number)) {
        throw new RangeError("Elias-Fano values must be strictly increasing");
      }
    }
    const length = values.length;
    const maximum = length === 0 ? -1 : (values[length - 1] as number);
    const resolvedUniverse = universe === undefined ? maximum + 1 : universe;
    assertInteger(resolvedUniverse, "universe");
    if (resolvedUniverse < 0 || resolvedUniverse > MAX_UNIVERSE) {
      throw new RangeError("universe must fit in an unsigned 32-bit range");
    }
    if (length > 0 && resolvedUniverse <= maximum) {
      throw new RangeError("universe must be greater than the largest value");
    }
    if (length === 0) {
      const empty = RankSelectBitVector.fromWords(new Uint32Array(0), 0);
      return new EliasFanoSequence(0, resolvedUniverse, 0, empty, 0, new Uint32Array(0));
    }
    const ratio = resolvedUniverse / length;
    const lowBits = Math.max(
      0,
      Math.min(31, Math.floor(Math.log2(ratio))),
    );
    const scale = 2 ** lowBits;
    const highLength = Math.floor(resolvedUniverse / scale) + length;
    const highWords = new Uint32Array(Math.ceil(highLength / 32));
    for (let index = 0; index < length; index++) {
      const high = Math.floor((values[index] as number) / scale);
      const position = high + index;
      if (position >= highLength) {
        throw new RangeError("Elias-Fano high part exceeds its universe");
      }
      highWords[position >>> 5] = (highWords[position >>> 5] as number) |
        (1 << (position & 31));
    }
    const high = RankSelectBitVector.fromWords(highWords, highLength);
    const packedLength = Math.ceil((length * lowBits) / 32);
    const lowValues = new Uint32Array(packedLength);
    const mask = lowBits === 0 ? 0 : scale - 1;
    for (let index = 0; index < length; index++) {
      const value = values[index] as number;
      if (lowBits === 0) {
        continue;
      }
      const low = value & mask;
      const bitPosition = index * lowBits;
      const word = bitPosition >>> 5;
      const offset = bitPosition & 31;
      lowValues[word] = ((lowValues[word] as number) | (low << offset)) >>> 0;
      if (offset + lowBits > 32 && word + 1 < packedLength) {
        lowValues[word + 1] = (
          (lowValues[word + 1] as number) | (low >>> (32 - offset))
        ) >>> 0;
      }
    }
    return new EliasFanoSequence(
      length,
      resolvedUniverse,
      lowBits,
      high,
      highLength,
      lowValues,
    );
  }

  /** O(1): number of stored values. */
  get length(): number {
    return this._length;
  }

  /** O(1): the declared universe bound. */
  get universe(): number {
    return this._universe;
  }

  /** O(1): high bit-vector bits plus the packed low words. */
  get bitSize(): number {
    return this._high.bitSize + this._lowValues.length * 32;
  }

  /** O(1): the value at index `i`. */
  get(index: number): number {
    assertInteger(index);
    if (index < 0 || index >= this._length) {
      throw new RangeError("index is out of range");
    }
    const high = (this._high.select(index) as number) - index;
    return high * this._scale + this.readLow(index);
  }

  /** O(1): the `k`-th value (0-based), or `undefined` past the end. */
  select(k: number): number | undefined {
    assertInteger(k, "k");
    if (k < 0) {
      throw new RangeError("k must not be negative");
    }
    if (k >= this._length) {
      return undefined;
    }
    return this.get(k);
  }

  /**
   * O(log(U/m)): number of stored values less than or equal to `value`. The high
   * directory locates the value's bucket in O(1); only that bucket is binary-searched.
   */
  rank(value: number): number {
    assertInteger(value, "value");
    if (this._length === 0 || value < this.get(0)) {
      return 0;
    }
    if (value >= this.get(this._length - 1)) {
      return this._length;
    }
    const bucket = Math.floor(value / this._scale);
    const zeros = this._high.zeros;
    if (bucket > zeros) {
      return this._length;
    }
    let start: number;
    let end: number;
    if (bucket < zeros) {
      start = bucket === 0
        ? 0
        : (this._high.select(bucket - 1, 0) as number) - (bucket - 1);
      end = (this._high.select(bucket, 0) as number) - bucket;
    } else {
      start = zeros === 0
        ? 0
        : (this._high.select(zeros - 1, 0) as number) - (zeros - 1);
      end = this._length;
    }
    let low = start;
    let high = end;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (this.get(middle) <= value) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  /** O(log(U/m)): index of the first value greater than or equal to `value`. */
  lowerBound(value: number): number {
    assertInteger(value, "value");
    if (this._length === 0 || value <= this.get(0)) {
      return 0;
    }
    if (value > this.get(this._length - 1)) {
      return this._length;
    }
    const bucket = Math.floor(value / this._scale);
    const zeros = this._high.zeros;
    if (bucket > zeros) {
      return this._length;
    }
    let start: number;
    let end: number;
    if (bucket < zeros) {
      start = bucket === 0
        ? 0
        : (this._high.select(bucket - 1, 0) as number) - (bucket - 1);
      end = (this._high.select(bucket, 0) as number) - bucket;
    } else {
      start = zeros === 0
        ? 0
        : (this._high.select(zeros - 1, 0) as number) - (zeros - 1);
      end = this._length;
    }
    let low = start;
    let high = end;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (this.get(middle) < value) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  /** O(log(U/m)): largest stored value at most `value`, or `undefined`. */
  predecessor(value: number): number | undefined {
    const count = this.rank(value);
    return count === 0 ? undefined : this.get(count - 1);
  }

  /** O(log(U/m)): smallest stored value at least `value`, or `undefined`. */
  successor(value: number): number | undefined {
    const index = this.lowerBound(value);
    return index >= this._length ? undefined : this.get(index);
  }

  /** O(m): a fresh array of the stored values. */
  toArray(): number[] {
    const result = new Array<number>(this._length);
    for (let index = 0; index < this._length; index++) {
      result[index] = this.get(index);
    }
    return result;
  }

  /** O(m): serializes the values and the declared universe. */
  serialize(): string {
    return serializeRecord("EliasFanoSequence", {
      universe: this._universe,
      values: this.toArray(),
    });
  }

  /** O(m): rebuilds and validates the encoding; an invalid payload throws `TypeError`. */
  static deserialize(json: unknown): EliasFanoSequence {
    const record = parseSerialized(json, "EliasFanoSequence");
    const universe = readInteger(record, "universe");
    const raw = readArray(record, "values");
    const values = new Array<number>(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readInteger({ values: raw[index] }, "values");
    }
    return rebuildFromPayload(() => EliasFanoSequence.fromSequence(values, universe));
  }

  /** O(m): recomputes the high/low split and checks every value. */
  validate(): true | string {
    const highStatus = this._high.validate();
    if (highStatus !== true) {
      return `high bits: ${highStatus}`;
    }
    if (this._high.ones !== this._length) {
      return "high bit count does not match the sequence length";
    }
    if (this._high.length !== this._highLength) {
      return "high bit-vector length is stale";
    }
    if (this._length > 0) {
      const expectedLowBits = Math.max(
        0,
        Math.min(31, Math.floor(Math.log2(this._universe / this._length))),
      );
      if (this._lowBits !== expectedLowBits || this._scale !== 2 ** this._lowBits) {
        return "low-bit width does not match the universe and length";
      }
      if (this._highLength !== Math.floor(this._universe / this._scale) + this._length) {
        return "high bit-vector length does not match the universe";
      }
    }
    if (this._lowValues.length !== Math.ceil((this._length * this._lowBits) / 32)) {
      return "packed low words have the wrong length";
    }
    let previous = -1;
    for (let index = 0; index < this._length; index++) {
      const high = (this._high.select(index) as number) - index;
      const value = high * this._scale + this.readLow(index);
      if (value <= previous) {
        return "decoded values are not strictly increasing";
      }
      if (value >= this._universe) {
        return "decoded value exceeds the universe";
      }
      previous = value;
    }
    return true;
  }

  private readLow(index: number): number {
    if (this._lowBits === 0) {
      return 0;
    }
    const bitPosition = index * this._lowBits;
    const word = bitPosition >>> 5;
    const offset = bitPosition & 31;
    let low = (this._lowValues[word] as number) >>> offset;
    if (offset + this._lowBits > 32 && word + 1 < this._lowValues.length) {
      low |= (this._lowValues[word + 1] as number) << (32 - offset);
    }
    return low & this._mask;
  }
}
