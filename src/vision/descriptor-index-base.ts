import {
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../core/index.ts";
import type { SerializedRecord } from "../core/index.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
} from "./features.ts";
import type {
  DescriptorIndex,
  DescriptorIndexStats,
  DescriptorMatch,
  DescriptorMetric,
  DescriptorSearchOptions,
} from "./descriptor-index-types.ts";

export interface IndexRecord<T> {
  id: number;
  descriptor: Float64Array | Uint32Array;
  value: T;
  alive: boolean;
}

export interface ResolvedSearchOptions {
  k: number;
  maxDistance: number;
  budget: number | undefined;
}

export function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

export function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

export function assertNonNegativeInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

export function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

export function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

export function assertArrayLike(
  value: unknown,
  name: string,
): ArrayLike<number> {
  if (
    value === null ||
    (typeof value !== "object" && typeof value !== "function") ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const length = (value as { length: number }).length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  return value as ArrayLike<number>;
}

export function resolveMetric(
  value: unknown,
  fallback: DescriptorMetric,
): DescriptorMetric {
  const metric = value === undefined ? fallback : value;
  if (
    metric !== "l2" &&
    metric !== "l2squared" &&
    metric !== "cosine" &&
    metric !== "hamming"
  ) {
    throw new TypeError("metric must be 'l2', 'l2squared', 'cosine', or 'hamming'");
  }
  return metric;
}

export function popcount32(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

export function hammingWords(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
): number {
  let distance = 0;
  for (let index = 0; index < a.length; index++) {
    distance += popcount32(((a[index] as number) ^ (b[index] as number)) >>> 0);
  }
  return distance;
}

export function resolveSearchOptions(
  options: DescriptorSearchOptions | undefined,
): ResolvedSearchOptions {
  if (options === undefined) {
    return { k: 1, maxDistance: Number.POSITIVE_INFINITY, budget: undefined };
  }
  const input = assertOptionsObject(options);
  const k =
    input.k === undefined ? 1 : assertNonNegativeInteger(input.k, "k");
  let maxDistance = Number.POSITIVE_INFINITY;
  if (input.maxDistance !== undefined) {
    if (typeof input.maxDistance !== "number" || Number.isNaN(input.maxDistance)) {
      throw new TypeError("maxDistance must be a number");
    }
    if (input.maxDistance < 0) {
      throw new RangeError("maxDistance must be non-negative");
    }
    maxDistance = input.maxDistance;
  }
  let budget: number | undefined;
  if (input.budget !== undefined) {
    budget = resolveBudget(input.budget);
  }
  return { k, maxDistance, budget };
}

export function resolveBudget(value: unknown): number {
  if (value === Number.POSITIVE_INFINITY) {
    return value;
  }
  return assertNonNegativeInteger(value, "budget");
}

export function sortMatches<T>(
  matches: DescriptorMatch<T>[],
): DescriptorMatch<T>[] {
  matches.sort(
    (a, b) => a.distance - b.distance || a.index - b.index,
  );
  return matches;
}

export abstract class DescriptorIndexBase<T>
  extends ContainerBase<DescriptorMatch<T>>
  implements DescriptorIndex<T>
{
  readonly dimensions: number;
  readonly metric: DescriptorMetric;
  protected readonly isBinary: boolean;
  protected _entries: IndexRecord<T>[] = [];
  protected _byId = new Map<number, IndexRecord<T>>();
  protected _nextId = 0;
  protected _tombstones = 0;
  protected _distanceEvaluations = 0;
  protected _queries = 0;

  protected constructor(dimensions: number, metric: DescriptorMetric) {
    super();
    const dims = assertPositiveInteger(dimensions, "dimensions");
    if (
      metric !== "l2" &&
      metric !== "l2squared" &&
      metric !== "cosine" &&
      metric !== "hamming"
    ) {
      throw new TypeError("metric must be 'l2', 'l2squared', 'cosine', or 'hamming'");
    }
    if (metric === "hamming" && dims % 32 !== 0) {
      throw new RangeError("dimensions must be a multiple of 32 for hamming");
    }
    this.dimensions = dims;
    this.metric = metric;
    this.isBinary = metric === "hamming";
  }

  abstract get exact(): boolean;

  protected abstract _knnSearch(
    query: Float64Array | Uint32Array,
    k: number,
    maxDistance: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[];

  protected abstract _radiusSearch(
    query: Float64Array | Uint32Array,
    radius: number,
    budget: number | undefined,
  ): DescriptorMatch<T>[];

  protected _onInsert(_record: IndexRecord<T>): void {}

  protected _onDelete(_record: IndexRecord<T>): void {}

  protected _onReset(): void {}

  protected _rebuild(_live: IndexRecord<T>[]): void {}

  protected _beforeQuery(): void {}

  protected _liveRecords(): IndexRecord<T>[] {
    const live: IndexRecord<T>[] = [];
    for (const record of this._entries) {
      if (record.alive) {
        live.push(record);
      }
    }
    return live;
  }

  protected _storeDistribution(descriptor: unknown): Float64Array | Uint32Array {
    const source = assertArrayLike(descriptor, "descriptor");
    if (this.isBinary) {
      const words = this.dimensions / 32;
      const length = source.length;
      if (source instanceof Uint32Array && length === words) {
        const copy = new Uint32Array(words);
        copy.set(source);
        return copy;
      }
      if (length === this.dimensions) {
        for (let bit = 0; bit < this.dimensions; bit++) {
          const value = source[bit] as number;
          if (typeof value !== "number") {
            throw new TypeError(`descriptor[${bit}] must be a number`);
          }
          if (value !== 0 && value !== 1) {
            throw new RangeError(`descriptor[${bit}] must be 0 or 1`);
          }
        }
        const copy = new Uint32Array(words);
        for (let word = 0; word < words; word++) {
          let value = 0;
          const base = word * 32;
          for (let bit = 0; bit < 32; bit++) {
            if ((source[base + bit] as number) === 1) {
              value |= 1 << bit;
            }
          }
          copy[word] = value >>> 0;
        }
        return copy;
      }
      if (length === words) {
        const copy = new Uint32Array(words);
        for (let word = 0; word < words; word++) {
          const value = source[word] as number;
          if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError(`descriptor[${word}] must be a finite number`);
          }
          if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
            throw new RangeError(`descriptor[${word}] must be a uint32`);
          }
          copy[word] = value;
        }
        return copy;
      }
      throw new RangeError(
        `descriptor must have length ${this.dimensions} (bits) or ${words} (words)`,
      );
    }
    if (source.length !== this.dimensions) {
      throw new RangeError(
        `descriptor must have length ${this.dimensions}`,
      );
    }
    const copy = new Float64Array(this.dimensions);
    let sumSquares = 0;
    for (let index = 0; index < this.dimensions; index++) {
      const value = source[index] as number;
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`descriptor[${index}] must be a finite number`);
      }
      copy[index] = value;
      const squared = value * value;
      if (this.metric === "cosine") {
        sumSquares += squared;
      }
    }
    if (this.metric === "cosine" && sumSquares === 0) {
      throw new RangeError("cosine descriptors must be non-zero");
    }
    return copy;
  }

  protected _distanceWithoutStats(
    query: Float64Array | Uint32Array,
    descriptor: Float64Array | Uint32Array,
  ): number {
    if (this.metric === "hamming") {
      return hammingWords(query, descriptor);
    }
    const a = query as Float64Array;
    const b = descriptor as Float64Array;
    const dims = this.dimensions;
    if (this.metric === "cosine") {
      let dot = 0;
      let normA = 0;
      let normB = 0;
      for (let index = 0; index < dims; index++) {
        const av = a[index] as number;
        const bv = b[index] as number;
        dot += av * bv;
        normA += av * av;
        normB += bv * bv;
      }
      return 1 - dot / Math.sqrt(normA * normB);
    }
    let sum = 0;
    for (let index = 0; index < dims; index++) {
      const difference = (a[index] as number) - (b[index] as number);
      sum += difference * difference;
    }
    return this.metric === "l2" ? Math.sqrt(sum) : sum;
  }

  protected _distance(
    query: Float64Array | Uint32Array,
    descriptor: Float64Array | Uint32Array,
  ): number {
    this._distanceEvaluations++;
    return this._distanceWithoutStats(query, descriptor);
  }

  insert(descriptor: ArrayLike<number> | Uint32Array, value: T): number {
    if (value === undefined) {
      throw new TypeError("value must not be undefined");
    }
    const stored = this._storeDistribution(descriptor);
    const id = this._nextId++;
    const record: IndexRecord<T> = {
      id,
      descriptor: stored,
      value,
      alive: true,
    };
    this._entries.push(record);
    this._byId.set(id, record);
    this._size++;
    this._onInsert(record);
    this.touch();
    return id;
  }

  build(
    descriptors: DescriptorMatrix | BinaryDescriptorSet,
    values?: Iterable<T>,
  ): void {
    if (this.isBinary) {
      if (!(descriptors instanceof BinaryDescriptorSet)) {
        throw new TypeError("descriptors must be a BinaryDescriptorSet");
      }
      if (descriptors.bits !== this.dimensions) {
        throw new RangeError("descriptor bit lengths must match");
      }
    } else {
      if (!(descriptors instanceof DescriptorMatrix)) {
        throw new TypeError("descriptors must be a DescriptorMatrix");
      }
      if (descriptors.dimensions !== this.dimensions) {
        throw new RangeError("descriptor dimensions must match");
      }
    }
    const count = descriptors.size;
    const stored = new Array<Float64Array | Uint32Array>(count);
    for (let index = 0; index < count; index++) {
      stored[index] = this._storeDistribution(descriptors.row(index));
    }
    let valueList: T[];
    if (values === undefined) {
      valueList = new Array<T>(count);
      for (let index = 0; index < count; index++) {
        valueList[index] = index as unknown as T;
      }
    } else {
      valueList = [];
      for (const value of values) {
        if (value === undefined) {
          throw new TypeError("values must not contain undefined");
        }
        valueList.push(value);
      }
      if (valueList.length !== count) {
        throw new RangeError("values must match the descriptor count");
      }
    }
    this._clearStorageOnly();
    this._onReset();
    for (let index = 0; index < count; index++) {
      const record: IndexRecord<T> = {
        id: index,
        descriptor: stored[index] as Float64Array | Uint32Array,
        value: valueList[index] as T,
        alive: true,
      };
      this._entries.push(record);
      this._byId.set(index, record);
    }
    this._size = count;
    this._nextId = count;
    this._tombstones = 0;
    this._rebuild(this._liveRecords());
    this.touch();
  }

  private _clearStorageOnly(): void {
    this._entries = [];
    this._byId.clear();
    this._nextId = 0;
    this._size = 0;
    this._tombstones = 0;
  }

  delete(index: number): boolean {
    const id = assertInteger(index, "index");
    const record = this._byId.get(id);
    if (record === undefined) {
      return false;
    }
    record.alive = false;
    this._byId.delete(id);
    this._size--;
    this._tombstones++;
    this._onDelete(record);
    this.touch();
    if (this._tombstones * 2 > this._size) {
      this._compactAndRebuild();
    }
    return true;
  }

  protected _compactAndRebuild(): void {
    this._entries = this._entries.filter((record) => record.alive);
    this._tombstones = 0;
    this._rebuild(this._entries);
  }

  override clear(): void {
    this._clearStorageOnly();
    this._onReset();
    this.touch();
  }

  protected _sortAndLimit(matches: DescriptorMatch<T>[], limit: number): DescriptorMatch<T>[] {
    sortMatches(matches);
    return matches.length > limit ? matches.slice(0, limit) : matches;
  }

  knn(
    query: ArrayLike<number> | Uint32Array,
    options?: DescriptorSearchOptions,
  ): DescriptorMatch<T>[] {
    const { k, maxDistance, budget } = resolveSearchOptions(options);
    const prepared = this._storeDistribution(query) as
      | Float64Array
      | Uint32Array;
    this._beforeQuery();
    this._queries++;
    if (k === 0) {
      return [];
    }
    const found = this._knnSearch(prepared, k, maxDistance, budget);
    const filtered = found.filter((match) => match.distance <= maxDistance);
    return this._sortAndLimit(filtered, k);
  }

  knnBatch(
    queries: DescriptorMatrix | BinaryDescriptorSet,
    options?: DescriptorSearchOptions,
  ): DescriptorMatch<T>[][] {
    if (this.isBinary) {
      if (!(queries instanceof BinaryDescriptorSet)) {
        throw new TypeError("queries must be a BinaryDescriptorSet");
      }
      if (queries.bits !== this.dimensions) {
        throw new RangeError("descriptor bit lengths must match");
      }
    } else {
      if (!(queries instanceof DescriptorMatrix)) {
        throw new TypeError("queries must be a DescriptorMatrix");
      }
      if (queries.dimensions !== this.dimensions) {
        throw new RangeError("descriptor dimensions must match");
      }
    }
    resolveSearchOptions(options);
    this._beforeQuery();
    const results = new Array<DescriptorMatch<T>[]>(queries.size);
    for (let index = 0; index < queries.size; index++) {
      results[index] = this.knn(queries.row(index), options);
    }
    return results;
  }

  radius(
    query: ArrayLike<number> | Uint32Array,
    radius: number,
    options?: { budget?: number },
  ): DescriptorMatch<T>[] {
    if (options !== undefined) {
      const input = assertOptionsObject(options);
      if (input.budget !== undefined) {
        resolveBudget(input.budget);
      }
    }
    const resolvedRadius = assertFiniteNumber(radius, "radius");
    if (resolvedRadius < 0) {
      throw new RangeError("radius must be non-negative");
    }
    const budget =
      options?.budget === undefined ? undefined : resolveBudget(options.budget);
    const prepared = this._storeDistribution(query) as
      | Float64Array
      | Uint32Array;
    this._beforeQuery();
    this._queries++;
    const found = this._radiusSearch(prepared, resolvedRadius, budget);
    const filtered = found.filter((match) => match.distance <= resolvedRadius);
    return sortMatches(filtered);
  }

  stats(): DescriptorIndexStats {
    return {
      distanceEvaluations: this._distanceEvaluations,
      queries: this._queries,
    };
  }

  resetStats(): void {
    this._distanceEvaluations = 0;
    this._queries = 0;
  }

  toArray(): DescriptorMatch<T>[] {
    const result: DescriptorMatch<T>[] = [];
    for (const record of this._entries) {
      if (record.alive) {
        result.push({
          index: record.id,
          value: record.value,
          distance: 0,
        });
      }
    }
    return result;
  }

  [Symbol.iterator](): IterableIterator<DescriptorMatch<T>> {
    return this.snapshotIterator(this.toArray());
  }

  validate(): true | string {
    if (!Number.isInteger(this.dimensions) || this.dimensions < 1) {
      return "dimensions must be a positive integer";
    }
    if (
      this.metric !== "l2" &&
      this.metric !== "l2squared" &&
      this.metric !== "cosine" &&
      this.metric !== "hamming"
    ) {
      return "metric is invalid";
    }
    if (this.metric === "hamming" && this.dimensions % 32 !== 0) {
      return "binary dimensions must be a multiple of 32";
    }
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (!Number.isInteger(this._nextId) || this._nextId < this._size) {
      return "nextId is invalid";
    }
    if (this._byId.size !== this._size) {
      return "id table size does not match size";
    }
    let liveCount = 0;
    let previousId = -1;
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      liveCount++;
      if (!Number.isInteger(record.id) || record.id < 0 || record.id >= this._nextId) {
        return "a live record has an invalid id";
      }
      if (record.id <= previousId) {
        return "live records are not in insertion order";
      }
      previousId = record.id;
      if (this._byId.get(record.id) !== record) {
        return "live record is missing from the id table";
      }
      if (record.value === undefined) {
        return "a live record has an undefined value";
      }
      const descriptor = record.descriptor;
      if (this.isBinary) {
        if (!(descriptor instanceof Uint32Array)) {
          return "binary descriptor must be a Uint32Array";
        }
        if (descriptor.length !== this.dimensions / 32) {
          return "binary descriptor has the wrong word count";
        }
      } else {
        if (!(descriptor instanceof Float64Array)) {
          return "float descriptor must be a Float64Array";
        }
        if (descriptor.length !== this.dimensions) {
          return "float descriptor has the wrong dimension";
        }
        let sumSquares = 0;
        for (let index = 0; index < this.dimensions; index++) {
          const value = descriptor[index] as number;
          if (!Number.isFinite(value)) {
            return "a descriptor component is not finite";
          }
          if (this.metric === "cosine") {
            sumSquares += value * value;
          }
        }
        if (this.metric === "cosine" && sumSquares === 0) {
          return "a cosine descriptor is zero";
        }
      }
    }
    if (liveCount !== this._size) {
      return "size does not match the live record count";
    }
    return true;
  }

  serialize(): string {
    const { entries, tombstones } = this._serializeBasePayload();
    return serializeRecord(this.constructor.name, {
      dimensions: this.dimensions,
      metric: this.metric,
      nextId: this._nextId,
      entries,
      tombstones,
    });
  }

  protected _serializeBasePayload(): {
    entries: Array<[number, number[], unknown]>;
    tombstones: number[];
  } {
    const entries: Array<[number, number[], unknown]> = [];
    for (const record of this._entries) {
      if (!record.alive) {
        continue;
      }
      entries.push([
        record.id,
        Array.from(record.descriptor),
        record.value,
      ]);
    }
    const tombstones: number[] = [];
    for (let id = 0; id < this._nextId; id++) {
      if (!this._byId.has(id)) {
        tombstones.push(id);
      }
    }
    return { entries, tombstones };
  }

  protected _restoreBase(record: SerializedRecord): void {
    const dimensions = readInteger(record, "dimensions");
    if (dimensions !== this.dimensions) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const metric = record.metric;
    if (metric !== this.metric) {
      throw new TypeError("metric does not match the serialized value");
    }
    const nextId = readInteger(record, "nextId");
    if (nextId < 0) {
      throw new TypeError("nextId must be non-negative");
    }
    const rawEntries = readArray(record, "entries");
    const records: IndexRecord<T>[] = [];
    let previousId = -1;
    for (let index = 0; index < rawEntries.length; index++) {
      const pair = rawEntries[index];
      if (!Array.isArray(pair) || pair.length !== 3) {
        throw new TypeError(`entries[${index}] must be [id, descriptor, value]`);
      }
      const id = pair[0];
      if (typeof id !== "number" || !Number.isInteger(id)) {
        throw new TypeError(`entries[${index}][0] must be an integer`);
      }
      if (id < 0 || id >= nextId) {
        throw new TypeError(`entries[${index}] id is out of range`);
      }
      if (id <= previousId) {
        throw new TypeError("entries must be in ascending id order");
      }
      previousId = id;
      const rawDescriptor = pair[1];
      if (!Array.isArray(rawDescriptor)) {
        throw new TypeError(`entries[${index}][1] must be an array`);
      }
      const descriptor = this._storeDistribution(rawDescriptor);
      const value = pair[2];
      if (value === undefined) {
        throw new TypeError(`entries[${index}][2] must not be undefined`);
      }
      records.push({
        id,
        descriptor,
        value: value as T,
        alive: true,
      });
    }
    const rawTombstones = readArray(record, "tombstones");
    const tombstoneSet = new Set<number>();
    for (let index = 0; index < rawTombstones.length; index++) {
      const id = rawTombstones[index];
      if (typeof id !== "number" || !Number.isInteger(id)) {
        throw new TypeError(`tombstones[${index}] must be an integer`);
      }
      if (id < 0 || id >= nextId) {
        throw new TypeError(`tombstones[${index}] is out of range`);
      }
      if (tombstoneSet.has(id)) {
        throw new TypeError("tombstones contains a duplicate id");
      }
      tombstoneSet.add(id);
    }
    const liveIds = new Set<number>();
    for (const entry of records) {
      if (tombstoneSet.has(entry.id)) {
        throw new TypeError("an id cannot be both live and a tombstone");
      }
      liveIds.add(entry.id);
    }
    if (records.length + tombstoneSet.size !== nextId) {
      throw new TypeError("entries and tombstones do not cover the id range");
    }
    this._clearStorageOnly();
    this._entries = records;
    for (const entry of records) {
      this._byId.set(entry.id, entry);
    }
    this._size = records.length;
    this._nextId = nextId;
    this._tombstones = tombstoneSet.size;
  }
}
