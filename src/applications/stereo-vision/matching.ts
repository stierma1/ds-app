import {
  ContainerBase,
  SeededRandom,
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readObject,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import { BinaryDescriptorSet, DescriptorMatrix } from "../../vision/index.ts";
import {
  HNSWIndex,
  IVFPQIndex,
  LinearDescriptorIndex,
  MultiIndexHash,
  RandomizedKdForest,
} from "../../vision/index.ts";
import type {
  DescriptorIndex,
  DescriptorMatch,
} from "../../vision/index.ts";
import type {
  MatchOptions,
  MatchRecord,
  MatchStatistics,
} from "./types.ts";

function assertOptionsObject(value: unknown, name = "options"): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function assertNonNegativeInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

interface ResolvedMatchOptions {
  index: "hnsw" | "kd-forest" | "ivfpq" | "linear" | "mih";
  ratio: number;
  crossCheck: boolean;
  budget: number | undefined;
  seed: number;
}

function resolveMatchOptions(
  value: unknown,
  binary: boolean,
): ResolvedMatchOptions {
  const input = assertOptionsObject(value);
  const fallback = binary ? "mih" : "hnsw";
  const index = input.index === undefined ? fallback : input.index;
  if (
    index !== "hnsw" &&
    index !== "kd-forest" &&
    index !== "ivfpq" &&
    index !== "linear" &&
    index !== "mih"
  ) {
    throw new TypeError(
      "index must be 'hnsw', 'kd-forest', 'ivfpq', 'linear', or 'mih'",
    );
  }
  if (binary && index !== "mih" && index !== "linear") {
    throw new TypeError("binary descriptors require the 'mih' or 'linear' index");
  }
  if (!binary && index === "mih") {
    throw new TypeError("the 'mih' index requires binary descriptors");
  }
  const ratio =
    input.ratio === undefined ? 0.8 : assertFiniteNumber(input.ratio, "ratio");
  if (ratio < 0 || ratio > 1) {
    throw new RangeError("ratio must be in [0, 1]");
  }
  let crossCheck = true;
  if (input.crossCheck !== undefined) {
    if (typeof input.crossCheck !== "boolean") {
      throw new TypeError("crossCheck must be a boolean");
    }
    crossCheck = input.crossCheck;
  }
  let budget: number | undefined;
  if (input.budget !== undefined) {
    if (input.budget === Number.POSITIVE_INFINITY) {
      budget = input.budget;
    } else {
      budget = assertNonNegativeInteger(input.budget, "budget");
    }
  }
  const seed =
    input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
  return { index, ratio, crossCheck, budget, seed };
}

function defaultStatistics(
  ratio: number,
  crossCheck: boolean,
  index: string,
): MatchStatistics {
  return {
    candidates: 0,
    ratioSurvivors: 0,
    crossCheckSurvivors: 0,
    mutualSurvivors: 0,
    kept: 0,
    queries: 0,
    distanceEvaluations: 0,
    ratio,
    crossCheck,
    index,
  };
}

/**
 * Columnar list of descriptor matches `(queryIndex, trainIndex, distance,
 * ratio)` sorted by ascending ratio. Ratios are `distance1 / distance2`.
 */
export class MatchSet extends ContainerBase<MatchRecord> {
  private _queryIndex: Int32Array;
  private _trainIndex: Int32Array;
  private _distance: Float32Array;
  private _ratio: Float32Array;
  private _statistics: MatchStatistics;

  constructor(
    options: {
      capacity?: number;
      queryIndex?: ArrayLike<number>;
      trainIndex?: ArrayLike<number>;
      distance?: ArrayLike<number>;
      ratio?: ArrayLike<number>;
      stats?: Partial<MatchStatistics>;
    } = {},
  ) {
    super();
    const input = assertOptionsObject(options);
    let capacity = 16;
    if (input.capacity !== undefined) {
      capacity = assertNonNegativeInteger(input.capacity, "capacity");
    }
    const provided = [
      input.queryIndex,
      input.trainIndex,
      input.distance,
      input.ratio,
    ];
    const hasArrays = provided.some((value) => value !== undefined);
    if (hasArrays) {
      if (provided.some((value) => value === undefined)) {
        throw new TypeError(
          "queryIndex, trainIndex, distance, and ratio must be supplied together",
        );
      }
      const query = input.queryIndex as ArrayLike<number>;
      const train = input.trainIndex as ArrayLike<number>;
      const dist = input.distance as ArrayLike<number>;
      const ratio = input.ratio as ArrayLike<number>;
      const count = query.length;
      if (
        train.length !== count ||
        dist.length !== count ||
        ratio.length !== count
      ) {
        throw new RangeError("match columns must have the same length");
      }
      capacity = Math.max(capacity, count);
      this._queryIndex = new Int32Array(capacity);
      this._trainIndex = new Int32Array(capacity);
      this._distance = new Float32Array(capacity);
      this._ratio = new Float32Array(capacity);
      for (let index = 0; index < count; index++) {
        const q = assertNonNegativeInteger(query[index], `queryIndex[${index}]`);
        const t = assertNonNegativeInteger(train[index], `trainIndex[${index}]`);
        const d = assertFiniteNumber(dist[index], `distance[${index}]`);
        const r = assertFiniteNumber(ratio[index], `ratio[${index}]`);
        if (r < 0 || r > 1) {
          throw new RangeError(`ratio[${index}] must be in [0, 1]`);
        }
        this._queryIndex[index] = q;
        this._trainIndex[index] = t;
        this._distance[index] = d;
        this._ratio[index] = r;
      }
      this._size = count;
    } else {
      this._queryIndex = new Int32Array(capacity);
      this._trainIndex = new Int32Array(capacity);
      this._distance = new Float32Array(capacity);
      this._ratio = new Float32Array(capacity);
    }
    const stats = input.stats === undefined ? {} : assertOptionsObject(input.stats, "stats");
    this._statistics = {
      ...defaultStatistics(
        typeof stats.ratio === "number" ? stats.ratio : 0.8,
        typeof stats.crossCheck === "boolean" ? stats.crossCheck : true,
        typeof stats.index === "string" ? stats.index : "hnsw",
      ),
      ...(stats as Partial<MatchStatistics>),
    };
    if (this._size > 1) {
      this.sortedByRatio();
    }
  }

  get length(): number {
    return this._size;
  }

  get queryIndex(): Int32Array {
    return this._queryIndex;
  }

  get trainIndex(): Int32Array {
    return this._trainIndex;
  }

  get distance(): Float32Array {
    return this._distance;
  }

  get ratio(): Float32Array {
    return this._ratio;
  }

  get stats(): MatchStatistics {
    return { ...this._statistics, kept: this._size };
  }

  setStats(stats: Partial<MatchStatistics>): this {
    this._statistics = {
      ...this._statistics,
      ...stats,
      kept: this._size,
    };
    return this;
  }

  private _ensureCapacity(required: number): void {
    const current = this._queryIndex.length;
    if (required <= current) {
      return;
    }
    let capacity = current === 0 ? 16 : current;
    while (capacity < required) {
      capacity *= 2;
    }
    const query = new Int32Array(capacity);
    query.set(this._queryIndex);
    const train = new Int32Array(capacity);
    train.set(this._trainIndex);
    const distance = new Float32Array(capacity);
    distance.set(this._distance);
    const ratio = new Float32Array(capacity);
    ratio.set(this._ratio);
    this._queryIndex = query;
    this._trainIndex = train;
    this._distance = distance;
    this._ratio = ratio;
  }

  push(match: MatchRecord): number {
    if (match === null || typeof match !== "object" || Array.isArray(match)) {
      throw new TypeError("match must be an object");
    }
    const queryIndex = assertNonNegativeInteger(match.queryIndex, "queryIndex");
    const trainIndex = assertNonNegativeInteger(match.trainIndex, "trainIndex");
    const distance = assertFiniteNumber(match.distance, "distance");
    const ratio = assertFiniteNumber(match.ratio, "ratio");
    if (ratio < 0 || ratio > 1) {
      throw new RangeError("ratio must be in [0, 1]");
    }
    let position = this._size;
    if (position > 0 && ratio < (this._ratio[position - 1] as number)) {
      position = 0;
      while (
        position < this._size &&
        (this._ratio[position] as number) <= ratio
      ) {
        position++;
      }
      this._ensureCapacity(this._size + 1);
      for (let index = this._size; index > position; index--) {
        this._queryIndex[index] = this._queryIndex[index - 1] as number;
        this._trainIndex[index] = this._trainIndex[index - 1] as number;
        this._distance[index] = this._distance[index - 1] as number;
        this._ratio[index] = this._ratio[index - 1] as number;
      }
    } else {
      this._ensureCapacity(position + 1);
    }
    this._queryIndex[position] = queryIndex;
    this._trainIndex[position] = trainIndex;
    this._distance[position] = distance;
    this._ratio[position] = ratio;
    this._size++;
    this.touch();
    return position;
  }

  get(index: number): MatchRecord {
    const position = assertInteger(index, "index");
    if (position < 0 || position >= this._size) {
      throw new RangeError("index is out of range");
    }
    return {
      queryIndex: this._queryIndex[position] as number,
      trainIndex: this._trainIndex[position] as number,
      distance: this._distance[position] as number,
      ratio: this._ratio[position] as number,
    };
  }

  select(indices: ArrayLike<number>): MatchSet {
    if (
      indices === null ||
      typeof indices !== "object" ||
      typeof (indices as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("indices must be an array-like of integers");
    }
    const result = new MatchSet({ capacity: indices.length });
    for (let index = 0; index < indices.length; index++) {
      result.push(this.get(indices[index] as number));
    }
    return result;
  }

  sortedByRatio(): this {
    const order = Array.from({ length: this._size }, (_, index) => index);
    order.sort((a, b) => {
      const ra = this._ratio[a] as number;
      const rb = this._ratio[b] as number;
      if (ra !== rb) {
        return ra - rb;
      }
      const qa = this._queryIndex[a] as number;
      const qb = this._queryIndex[b] as number;
      if (qa !== qb) {
        return qa - qb;
      }
      return (this._trainIndex[a] as number) - (this._trainIndex[b] as number);
    });
    const query = new Int32Array(this._size);
    const train = new Int32Array(this._size);
    const distance = new Float32Array(this._size);
    const ratio = new Float32Array(this._size);
    for (let position = 0; position < this._size; position++) {
      const source = order[position] as number;
      query[position] = this._queryIndex[source] as number;
      train[position] = this._trainIndex[source] as number;
      distance[position] = this._distance[source] as number;
      ratio[position] = this._ratio[source] as number;
    }
    this._queryIndex = query;
    this._trainIndex = train;
    this._distance = distance;
    this._ratio = ratio;
    this.touch();
    return this;
  }

  override clear(): void {
    this._size = 0;
    this._statistics = {
      ...this._statistics,
      candidates: 0,
      ratioSurvivors: 0,
      crossCheckSurvivors: 0,
      mutualSurvivors: 0,
      kept: 0,
      queries: 0,
      distanceEvaluations: 0,
    };
    this.touch();
  }

  override toArray(): MatchRecord[] {
    const result = new Array<MatchRecord>(this._size);
    for (let index = 0; index < this._size; index++) {
      result[index] = this.get(index);
    }
    return result;
  }

  override [Symbol.iterator](): IterableIterator<MatchRecord> {
    return this.snapshotIterator(this.toArray());
  }

  override validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (
      !(this._queryIndex instanceof Int32Array) ||
      !(this._trainIndex instanceof Int32Array) ||
      !(this._distance instanceof Float32Array) ||
      !(this._ratio instanceof Float32Array)
    ) {
      return "match columns have the wrong type";
    }
    const capacity = this._queryIndex.length;
    if (
      this._trainIndex.length !== capacity ||
      this._distance.length !== capacity ||
      this._ratio.length !== capacity
    ) {
      return "match columns have different capacities";
    }
    if (this._size > capacity) {
      return "size exceeds column capacity";
    }
    for (let index = 0; index < this._size; index++) {
      if (
        !Number.isInteger(this._queryIndex[index]) ||
        (this._queryIndex[index] as number) < 0 ||
        !Number.isInteger(this._trainIndex[index]) ||
        (this._trainIndex[index] as number) < 0
      ) {
        return `match ${index} has an invalid index`;
      }
      if (
        !Number.isFinite(this._distance[index]) ||
        !Number.isFinite(this._ratio[index])
      ) {
        return `match ${index} has a non-finite column`;
      }
      if (index > 0 && (this._ratio[index - 1] as number) > (this._ratio[index] as number)) {
        return "matches are not sorted by ratio";
      }
    }
    return true;
  }

  override serialize(): string {
    return serializeRecord("MatchSet", {
      queryIndex: Array.from(this._queryIndex.subarray(0, this._size)),
      trainIndex: Array.from(this._trainIndex.subarray(0, this._size)),
      distance: Array.from(this._distance.subarray(0, this._size)),
      ratio: Array.from(this._ratio.subarray(0, this._size)),
      stats: { ...this._statistics, kept: this._size },
    });
  }

  static deserialize(json: unknown): MatchSet {
    const record = parseSerialized(json, "MatchSet");
    const queryRaw = readArray(record, "queryIndex");
    const trainRaw = readArray(record, "trainIndex");
    const distanceRaw = readArray(record, "distance");
    const ratioRaw = readArray(record, "ratio");
    const count = queryRaw.length;
    if (
      trainRaw.length !== count ||
      distanceRaw.length !== count ||
      ratioRaw.length !== count
    ) {
      throw new TypeError("match columns must have the same length");
    }
    const query = new Array<number>(count);
    const train = new Array<number>(count);
    const distance = new Array<number>(count);
    const ratio = new Array<number>(count);
    for (let index = 0; index < count; index++) {
      query[index] = readNumberValue(queryRaw[index], `queryIndex[${index}]`);
      train[index] = readNumberValue(trainRaw[index], `trainIndex[${index}]`);
      distance[index] = readNumberValue(distanceRaw[index], `distance[${index}]`);
      ratio[index] = readNumberValue(ratioRaw[index], `ratio[${index}]`);
    }
    let stats: Partial<MatchStatistics> | undefined;
    if (record.stats !== undefined) {
      const statsRecord = readObject(record.stats, "stats");
      stats = {
        candidates: readInteger(statsRecord, "candidates"),
        ratioSurvivors: readInteger(statsRecord, "ratioSurvivors"),
        crossCheckSurvivors: readInteger(statsRecord, "crossCheckSurvivors"),
        mutualSurvivors: statsRecord.mutualSurvivors === undefined ? readInteger(statsRecord, "crossCheckSurvivors") : readInteger(statsRecord, "mutualSurvivors"),
        kept: readInteger(statsRecord, "kept"),
        queries: readInteger(statsRecord, "queries"),
        distanceEvaluations: readInteger(statsRecord, "distanceEvaluations"),
        ratio: readNumberValue(statsRecord.ratio, "stats.ratio"),
        crossCheck:
          typeof statsRecord.crossCheck === "boolean"
            ? statsRecord.crossCheck
            : (() => { throw new TypeError("stats.crossCheck must be a boolean"); })(),
        index: typeof statsRecord.index === "string" ? statsRecord.index : "hnsw",
      };
    }
    const result = new MatchSet({
      capacity: count,
      queryIndex: query,
      trainIndex: train,
      distance,
      ratio,
      ...(stats === undefined ? {} : { stats }),
    });
    if (result.validate() !== true) {
      throw new TypeError("serialized match set is malformed");
    }
    return result;
  }
}

function createIndex<T>(
  options: ResolvedMatchOptions,
  descriptors: DescriptorMatrix | BinaryDescriptorSet,
  reverse = false,
): DescriptorIndex<T> {
  const seed = reverse ? (options.seed + 1) >>> 0 : options.seed;
  if (descriptors instanceof BinaryDescriptorSet) {
    if (options.index === "linear") {
      return new LinearDescriptorIndex<T>({
        dimensions: descriptors.bits,
        metric: "hamming",
      });
    }
    return new MultiIndexHash<T>({ bits: descriptors.bits });
  }
  if (options.index === "linear") {
    return new LinearDescriptorIndex<T>({
      dimensions: descriptors.dimensions,
      metric: "l2",
    });
  }
  if (options.index === "kd-forest") {
    return new RandomizedKdForest<T>({
      dimensions: descriptors.dimensions,
      metric: "l2",
      seed,
    });
  }
  if (options.index === "ivfpq") {
    const count = descriptors.size;
    const nlist = Math.max(1, Math.min(64, Math.floor(Math.sqrt(Math.max(1, count)))));
    let subquantizers = 8;
    while (
      subquantizers > 1 &&
      descriptors.dimensions % subquantizers !== 0
    ) {
      subquantizers--;
    }
    return new IVFPQIndex<T>({
      dimensions: descriptors.dimensions,
      metric: "l2",
      nlist,
      subquantizers,
      bits: 4,
      nprobe: nlist,
      rerank: Math.max(8, nlist),
      seed,
    });
  }
  return new HNSWIndex<T>({
    dimensions: descriptors.dimensions,
    metric: "l2",
    seed,
    efSearch: Math.min(256, Math.max(64, descriptors.size)),
  });
}

function buildIndex<T>(
  index: DescriptorIndex<T>,
  descriptors: DescriptorMatrix | BinaryDescriptorSet,
): void {
  if (index instanceof IVFPQIndex && descriptors instanceof DescriptorMatrix) {
    index.train(descriptors);
  }
  index.build(descriptors);
}

function searchOptions(options: ResolvedMatchOptions, k: number) {
  return {
    k,
    ...(options.budget === undefined ? {} : { budget: options.budget }),
  };
}

/**
 * Matches descriptors from `a` to `b` with the ratio test and optional mutual
 * cross-check. Queries are `a` and train entries are `b`; the result is sorted
 * by ascending ratio.
 */
export function matchDescriptors(
  a: DescriptorMatrix | BinaryDescriptorSet,
  b: DescriptorMatrix | BinaryDescriptorSet,
  options: MatchOptions = {},
): MatchSet {
  const aFloat = a instanceof DescriptorMatrix;
  const bFloat = b instanceof DescriptorMatrix;
  if (!aFloat && !(a instanceof BinaryDescriptorSet)) {
    throw new TypeError("a must be a DescriptorMatrix or BinaryDescriptorSet");
  }
  if (!bFloat && !(b instanceof BinaryDescriptorSet)) {
    throw new TypeError("b must be a DescriptorMatrix or BinaryDescriptorSet");
  }
  if (aFloat !== bFloat) {
    throw new TypeError("descriptor kinds must match");
  }
  if (aFloat) {
    if ((a as DescriptorMatrix).dimensions !== (b as DescriptorMatrix).dimensions) {
      throw new RangeError("descriptor dimensions must match");
    }
  } else if ((a as BinaryDescriptorSet).bits !== (b as BinaryDescriptorSet).bits) {
    throw new RangeError("descriptor bit lengths must match");
  }
  const resolved = resolveMatchOptions(options, !aFloat);
  const result = new MatchSet({
    stats: {
      ratio: resolved.ratio,
      crossCheck: resolved.crossCheck,
      index: resolved.index,
    },
  });
  const queryCount = a.size;
  const trainCount = b.size;
  result.setStats({
    candidates: queryCount,
    ratio: resolved.ratio,
    crossCheck: resolved.crossCheck,
    index: resolved.index,
  });
  if (queryCount === 0 || trainCount === 0) {
    return result;
  }

  const forward = createIndex<number>(resolved, b, false);
  buildIndex(forward, b);
  const forwardMatches = forward.knnBatch(
    a,
    searchOptions(resolved, 2),
  );
  const forwardStats = forward.stats();
  let queries = forwardStats.queries;
  let distanceEvaluations = forwardStats.distanceEvaluations;

  interface RatioSurvivor {
    queryIndex: number;
    trainIndex: number;
    distance: number;
    ratio: number;
  }
  const survivors: RatioSurvivor[] = [];
  for (let queryIndex = 0; queryIndex < forwardMatches.length; queryIndex++) {
    const neighbors = forwardMatches[queryIndex] as DescriptorMatch<number>[];
    if (neighbors.length === 0) {
      continue;
    }
    const first = neighbors[0] as DescriptorMatch<number>;
    const second = neighbors[1];
    const d1 = first.distance;
    const d2 = second === undefined ? Number.POSITIVE_INFINITY : second.distance;
    let ratio: number;
    if (d2 === Number.POSITIVE_INFINITY) {
      ratio = 0;
    } else if (d2 === 0) {
      ratio = d1 === 0 ? 1 : 0;
    } else {
      ratio = d1 / d2;
    }
    if (ratio < resolved.ratio) {
      survivors.push({
        queryIndex,
        trainIndex: first.index,
        distance: d1,
        ratio,
      });
    }
  }
  result.setStats({
    candidates: queryCount,
    ratioSurvivors: survivors.length,
  });

  let kept = survivors;
  if (resolved.crossCheck && survivors.length > 0) {
    const reverse = createIndex<number>(resolved, a, true);
    buildIndex(reverse, a);
    const reverseNearest = new HashMap<number, number>();
    const uniqueTrain: number[] = [];
    const seen = new Set<number>();
    for (const survivor of survivors) {
      if (!seen.has(survivor.trainIndex)) {
        seen.add(survivor.trainIndex);
        uniqueTrain.push(survivor.trainIndex);
      }
    }
    for (const trainIndex of uniqueTrain) {
      const row = b.row(trainIndex);
      const neighbors = reverse.knn(row, { k: 1, ...(resolved.budget === undefined ? {} : { budget: resolved.budget }) });
      if (neighbors.length > 0) {
        reverseNearest.set(trainIndex, (neighbors[0] as DescriptorMatch<number>).index);
      }
    }
    const reverseStats = reverse.stats();
    queries += reverseStats.queries;
    distanceEvaluations += reverseStats.distanceEvaluations;
    const forwardLookup = new HashMap<number, number>();
    for (const survivor of survivors) {
      forwardLookup.set(survivor.trainIndex, survivor.queryIndex);
    }
    const mutual: RatioSurvivor[] = [];
    for (const survivor of survivors) {
      const mapped = forwardLookup.get(survivor.trainIndex);
      if (
        mapped === survivor.queryIndex &&
        reverseNearest.get(survivor.trainIndex) === survivor.queryIndex
      ) {
        mutual.push(survivor);
      }
    }
    kept = mutual;
  }

  const sorted = kept.slice().sort((left, right) => {
    if (left.ratio !== right.ratio) {
      return left.ratio - right.ratio;
    }
    if (left.queryIndex !== right.queryIndex) {
      return left.queryIndex - right.queryIndex;
    }
    return left.trainIndex - right.trainIndex;
  });
  const capacity = sorted.length;
  for (const match of sorted) {
    const position = result.push(match);
    if (position < capacity) {
      // no-op; push grows as needed
    }
  }
  result.setStats({
    candidates: queryCount,
    ratioSurvivors: survivors.length,
    crossCheckSurvivors: resolved.crossCheck ? kept.length : survivors.length,
    mutualSurvivors: resolved.crossCheck ? kept.length : survivors.length,
    kept: result.size,
    queries,
    distanceEvaluations,
    ratio: resolved.ratio,
    crossCheck: resolved.crossCheck,
    index: resolved.index,
  });
  return result;
}

export { SeededRandom };
