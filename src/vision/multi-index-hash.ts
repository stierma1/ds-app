import {
  parseSerialized,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import { HashMap } from "../hash-tables/separate-chaining.ts";
import {
  DescriptorIndexBase,
  assertOptionsObject,
  assertPositiveInteger,
  type IndexRecord,
} from "./descriptor-index-base.ts";
import type {
  DescriptorMatch,
  MultiIndexHashOptions,
} from "./descriptor-index-types.ts";

type SubstringKey = number | string;

interface Segment {
  start: number;
  length: number;
  numeric: boolean;
}

function computeSegments(bits: number, count: number): Segment[] {
  const baseLength = Math.floor(bits / count);
  const remainder = bits % count;
  const segments: Segment[] = [];
  let start = 0;
  for (let index = 0; index < count; index++) {
    const length = index < remainder ? baseLength + 1 : baseLength;
    segments.push({ start, length, numeric: length <= 32 });
    start += length;
  }
  return segments;
}

function extractKey(
  words: Uint32Array,
  segment: Segment,
): SubstringKey {
  if (segment.numeric) {
    let value = 0;
    for (let bit = 0; bit < segment.length; bit++) {
      const position = segment.start + bit;
      if ((((words[position >>> 5] as number) >>> (position & 31)) & 1) === 1) {
        value |= 1 << bit;
      }
    }
    return value >>> 0;
  }
  const chars = new Array<string>(segment.length);
  for (let bit = 0; bit < segment.length; bit++) {
    const position = segment.start + bit;
    chars[bit] =
      ((((words[position >>> 5] as number) >>> (position & 31)) & 1) === 1)
        ? "1"
        : "0";
  }
  return chars.join("");
}

function enumerateVariants(
  key: SubstringKey,
  length: number,
  radius: number,
  callback: (variant: SubstringKey) => void,
): void {
  const limit = Math.min(radius, length);
  if (typeof key === "number") {
    const visit = (start: number, remaining: number, mask: number): void => {
      if (remaining === 0) {
        callback((key ^ mask) >>> 0);
        return;
      }
      for (let bit = start; bit <= length - remaining; bit++) {
        visit(bit + 1, remaining - 1, (mask | (1 << bit)) >>> 0);
      }
    };
    for (let flips = 0; flips <= limit; flips++) {
      visit(0, flips, 0);
    }
    return;
  }
  const chars = key.split("");
  const visit = (start: number, remaining: number): void => {
    if (remaining === 0) {
      callback(chars.join(""));
      return;
    }
    for (let bit = start; bit <= length - remaining; bit++) {
      const previous = chars[bit] as string;
      chars[bit] = previous === "0" ? "1" : "0";
      visit(bit + 1, remaining - 1);
      chars[bit] = previous;
    }
  };
  for (let flips = 0; flips <= limit; flips++) {
    visit(0, flips);
  }
}

function defaultSubstrings(bits: number, count: number): number {
  if (count <= 2) {
    return bits;
  }
  const value = Math.max(
    1,
    Math.round(bits / Math.log2(count)),
  );
  return Math.min(bits, value);
}

export class MultiIndexHash<T> extends DescriptorIndexBase<T> {
  private readonly _fixedSubstrings: number | undefined;
  private _m = 0;
  private _segments: Segment[] = [];
  private _tables: Array<HashMap<SubstringKey, number[]>> | null = null;

  constructor(options: MultiIndexHashOptions) {
    const input = assertOptionsObject(options);
    if (input.bits === undefined) {
      throw new TypeError("bits is required");
    }
    const bits = input.bits as number;
    super(bits, "hamming");
    let substrings: number | undefined;
    if (input.substrings !== undefined) {
      substrings = assertPositiveInteger(input.substrings, "substrings");
      if (substrings > bits) {
        throw new RangeError("substrings must not exceed bits");
      }
    }
    this._fixedSubstrings = substrings;
    this._m = substrings ?? 0;
  }

  get exact(): boolean {
    return true;
  }

  get bits(): number {
    return this.dimensions;
  }

  get substrings(): number {
    return this._m;
  }

  private _ensureTables(): void {
    if (this._tables !== null) {
      return;
    }
    const count =
      this._fixedSubstrings ??
      defaultSubstrings(this.dimensions, this._size);
    this._m = count;
    this._segments = computeSegments(this.dimensions, count);
    const tables: Array<HashMap<SubstringKey, number[]>> = [];
    for (let index = 0; index < count; index++) {
      tables.push(new HashMap<SubstringKey, number[]>());
    }
    this._tables = tables;
    for (const record of this._entries) {
      if (record.alive) {
        this._addToTables(record);
      }
    }
  }

  private _addToTables(record: IndexRecord<T>): void {
    const tables = this._tables;
    if (tables === null) {
      return;
    }
    const words = record.descriptor as Uint32Array;
    for (let segmentIndex = 0; segmentIndex < this._segments.length; segmentIndex++) {
      const table = tables[segmentIndex] as HashMap<SubstringKey, number[]>;
      const key = extractKey(words, this._segments[segmentIndex] as Segment);
      const bucket = table.get(key);
      if (bucket === undefined) {
        table.set(key, [record.id]);
      } else {
        bucket.push(record.id);
      }
    }
  }

  private _removeFromTables(record: IndexRecord<T>): void {
    const tables = this._tables;
    if (tables === null) {
      return;
    }
    const words = record.descriptor as Uint32Array;
    for (let segmentIndex = 0; segmentIndex < this._segments.length; segmentIndex++) {
      const table = tables[segmentIndex] as HashMap<SubstringKey, number[]>;
      const key = extractKey(words, this._segments[segmentIndex] as Segment);
      const bucket = table.get(key);
      if (bucket === undefined) {
        continue;
      }
      const position = bucket.indexOf(record.id);
      if (position >= 0) {
        bucket.splice(position, 1);
      }
      if (bucket.length === 0) {
        table.delete(key);
      }
    }
  }

  protected override _onInsert(record: IndexRecord<T>): void {
    if (this._tables !== null) {
      this._addToTables(record);
    }
  }

  protected override _onDelete(record: IndexRecord<T>): void {
    if (this._tables !== null) {
      this._removeFromTables(record);
    }
  }

  protected override _onReset(): void {
    this._tables = null;
    this._m = this._fixedSubstrings ?? 0;
    this._segments = [];
  }

  protected override _rebuild(_live: IndexRecord<T>[]): void {
    this._tables = null;
    this._m = this._fixedSubstrings ?? 0;
    this._segments = [];
    this._ensureTables();
  }

  private _collectFromSegment(
    segmentIndex: number,
    queryKey: SubstringKey,
    radius: number,
    ids: Set<number>,
  ): void {
    const tables = this._tables as Array<HashMap<SubstringKey, number[]>>;
    const table = tables[segmentIndex] as HashMap<SubstringKey, number[]>;
    const segment = this._segments[segmentIndex] as Segment;
    if (radius >= segment.length) {
      for (const bucket of table.values()) {
        for (const id of bucket) {
          ids.add(id);
        }
      }
      return;
    }
    enumerateVariants(queryKey, segment.length, radius, (variant) => {
      const bucket = table.get(variant);
      if (bucket === undefined) {
        return;
      }
      for (const id of bucket) {
        ids.add(id);
      }
    });
  }

  private _queryKeys(query: Uint32Array): SubstringKey[] {
    return this._segments.map((segment) => extractKey(query, segment));
  }

  private _scoredMatches(scores: Map<number, number>): DescriptorMatch<T>[] {
    const matches: DescriptorMatch<T>[] = [];
    for (const [id, distance] of scores) {
      const record = this._byId.get(id);
      if (record === undefined || !record.alive) {
        continue;
      }
      matches.push({
        index: record.id,
        value: record.value,
        distance,
      });
    }
    return matches;
  }

  protected override _knnSearch(
    query: Float64Array | Uint32Array,
    k: number,
    _maxDistance: number,
    _budget: number | undefined,
  ): DescriptorMatch<T>[] {
    this._ensureTables();
    if (this._size === 0 || k === 0) {
      return [];
    }
    const words = query as Uint32Array;
    const keys = this._queryKeys(words);
    const scores = new Map<number, number>();
    const m = this._m;
    let maxLength = 0;
    for (const segment of this._segments) {
      if (segment.length > maxLength) {
        maxLength = segment.length;
      }
    }
    for (let radius = 0; radius <= maxLength; radius++) {
      const candidates = new Set<number>();
      for (let segmentIndex = 0; segmentIndex < m; segmentIndex++) {
        this._collectFromSegment(
          segmentIndex,
          keys[segmentIndex] as SubstringKey,
          radius,
          candidates,
        );
      }
      for (const id of candidates) {
        if (scores.has(id)) {
          continue;
        }
        const record = this._byId.get(id);
        if (record === undefined || !record.alive) {
          continue;
        }
        scores.set(
          id,
          this._distance(words, record.descriptor as Uint32Array),
        );
      }
      if (scores.size === this._size) {
        break;
      }
      if (scores.size >= k) {
        const matches = this._scoredMatches(scores).sort(
          (a, b) => a.distance - b.distance || a.index - b.index,
        );
        if (
          (matches[k - 1] as DescriptorMatch<T>).distance <=
          m * (radius + 1) - 1
        ) {
          break;
        }
      }
    }
    return this._scoredMatches(scores);
  }

  protected override _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    _budget: number | undefined,
  ): DescriptorMatch<T>[] {
    this._ensureTables();
    if (this._size === 0) {
      return [];
    }
    const words = query as Uint32Array;
    const keys = this._queryKeys(words);
    const m = this._m;
    const substringRadius = Math.floor(radius / m);
    const candidateIds = new Set<number>();
    for (let segmentIndex = 0; segmentIndex < m; segmentIndex++) {
      this._collectFromSegment(
        segmentIndex,
        keys[segmentIndex] as SubstringKey,
        substringRadius,
        candidateIds,
      );
    }
    const matches: DescriptorMatch<T>[] = [];
    for (const id of candidateIds) {
      const record = this._byId.get(id);
      if (record === undefined || !record.alive) {
        continue;
      }
      const distance = this._distance(words, record.descriptor as Uint32Array);
      if (distance <= radius) {
        matches.push({
          index: record.id,
          value: record.value,
          distance,
        });
      }
    }
    return matches;
  }

  override serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    const substrings =
      this._m > 0 ? this._m : this._fixedSubstrings ?? null;
    return serializeRecord("MultiIndexHash", {
      dimensions: this.dimensions,
      metric: this.metric,
      bits: this.dimensions,
      substrings,
      nextId: this._nextId,
      entries,
      tombstones,
    });
  }

  static deserialize<T>(json: unknown): MultiIndexHash<T> {
    const record = parseSerialized(json, "MultiIndexHash");
    const bits = readInteger(record, "bits");
    if (bits % 32 !== 0) {
      throw new TypeError("bits must be a multiple of 32");
    }
    const rawSubstrings = record.substrings;
    let substrings: number | undefined;
    if (rawSubstrings === null) {
      substrings = undefined;
    } else if (typeof rawSubstrings === "number" && Number.isInteger(rawSubstrings)) {
      substrings = rawSubstrings;
    } else {
      throw new TypeError("substrings must be an integer or null");
    }
    const index = new MultiIndexHash<T>({ bits, substrings });
    index._restoreBase(record);
    index._rebuild(index._liveRecords());
    if (index.validate() !== true) {
      throw new TypeError("serialized multi-index hash is malformed");
    }
    return index;
  }

  override validate(): true | string {
    const base = super.validate();
    if (base !== true) {
      return base;
    }
    if (this.metric !== "hamming") {
      return "metric must be hamming";
    }
    if (
      this._fixedSubstrings !== undefined &&
      (this._fixedSubstrings < 1 || this._fixedSubstrings > this.dimensions)
    ) {
      return "fixed substring count is out of range";
    }
    if (this._tables !== null) {
      if (this._tables.length !== this._m || this._segments.length !== this._m) {
        return "substring tables do not match the substring count";
      }
      let totalLength = 0;
      for (const segment of this._segments) {
        totalLength += segment.length;
      }
      if (totalLength !== this.dimensions) {
        return "substring segments do not cover the code";
      }
      for (const record of this._entries) {
        if (!record.alive) {
          continue;
        }
        const words = record.descriptor as Uint32Array;
        for (let segmentIndex = 0; segmentIndex < this._m; segmentIndex++) {
          const key = extractKey(
            words,
            this._segments[segmentIndex] as Segment,
          );
          const bucket = (
            this._tables[segmentIndex] as HashMap<SubstringKey, number[]>
          ).get(key);
          if (bucket === undefined || !bucket.includes(record.id)) {
            return `live entry ${record.id} is missing from a substring table`;
          }
        }
      }
    }
    return true;
  }
}
