import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readString,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { agglomerativeClustering } from "./agglomerative.ts";
import { apriori } from "./apriori.ts";
import { normalizeTransactions } from "./common.ts";
import { dbscan } from "./dbscan.ts";
import { fpGrowth } from "./fp-growth.ts";
import { kMeans } from "./kmeans.ts";
import { LshIndex, localitySensitiveHashing } from "./lsh.ts";
import type { LshVectorInput } from "./lsh.ts";
import type {
  AgglomerativeOptions,
  AgglomerativeResult,
  DataMiningDatasetInput,
  DataMiningDatasetKind,
  DataMiningEntry,
  DataMiningFrequentItemsetOptions,
  DataMiningPoint,
  DbscanOptions,
  DbscanResult,
  FrequentItem,
  FrequentItemset,
  FrequentItemsetOptions,
  KMeansOptions,
  KMeansResult,
  LshFeature,
  LshItem,
  LshOptions,
  LshPair,
  LshSearchOptions,
} from "./types.ts";

interface NormalizedLshItem {
  readonly key: unknown;
  readonly vector: readonly number[] | null;
  readonly features: readonly LshFeature[] | null;
}

interface CacheEntry {
  readonly version: number;
  readonly value: unknown;
}

interface BaseRecord {
  readonly id: string;
  readonly version: number;
  readonly cache: Map<string, CacheEntry>;
}

interface TransactionRecord extends BaseRecord {
  readonly kind: "transactions";
  readonly transactions: FrequentItem[][];
}

interface PointRecord extends BaseRecord {
  readonly kind: "points";
  readonly points: number[][];
}

interface VectorRecord extends BaseRecord {
  readonly kind: "vectors";
  readonly items: NormalizedLshItem[];
}

type DatasetRecord = TransactionRecord | PointRecord | VectorRecord;

function assertId(id: unknown, name = "id"): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

function normalizeStoredVectorItem(
  item: LshItem,
  name: string,
): NormalizedLshItem {
  if (item === null || typeof item !== "object" || Array.isArray(item)) {
    throw new TypeError(`${name} must be an object with a key`);
  }
  assertDefined(item.key, `${name}.key`);
  let vector: number[] | null = null;
  let features: LshFeature[] | null = null;
  if (item.vector !== undefined) {
    if (!Array.isArray(item.vector)) {
      throw new TypeError(
        `${name}.vector must be an array of finite numbers`,
      );
    }
    const copy = new Array<number>(item.vector.length);
    for (let index = 0; index < item.vector.length; index++) {
      const value = item.vector[index];
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(
          `${name}.vector[${index}] must be a finite number`,
        );
      }
      copy[index] = Object.is(value, -0) ? 0 : value;
    }
    if (copy.length < 1) {
      throw new RangeError(`${name}.vector must have at least one dimension`);
    }
    vector = copy;
  }
  const rawFeatures = item.features ?? item.set;
  if (rawFeatures !== undefined) {
    if (
      rawFeatures === null ||
      typeof rawFeatures !== "object" ||
      typeof (rawFeatures as Iterable<unknown>)[Symbol.iterator] !== "function" ||
      typeof rawFeatures === "string"
    ) {
      throw new TypeError(
        `${name}.features must be an iterable of features`,
      );
    }
    const set = new Set<LshFeature>();
    for (const raw of rawFeatures) {
      if (typeof raw === "string") {
        set.add(raw);
      } else if (typeof raw === "number" && Number.isFinite(raw)) {
        set.add(Object.is(raw, -0) ? 0 : raw);
      } else {
        throw new TypeError(
          `${name}.features must contain strings or finite numbers`,
        );
      }
    }
    features = [...set];
  }
  if (vector === null && features === null) {
    throw new TypeError(
      `${name} must provide a vector or features`,
    );
  }
  return { key: item.key, vector, features };
}

function normalizeStoredVectors(
  items: Iterable<LshItem>,
): NormalizedLshItem[] {
  if (
    items === null ||
    typeof items !== "object" ||
    typeof (items as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof items === "string"
  ) {
    throw new TypeError("items must be an iterable of LshItem objects");
  }
  const result: NormalizedLshItem[] = [];
  const seen = new Map<unknown, true>();
  let index = 0;
  for (const item of items) {
    const normalized = normalizeStoredVectorItem(
      item,
      `items[${index}]`,
    );
    if (seen.has(normalized.key)) {
      throw new RangeError("vector item keys must be unique");
    }
    seen.set(normalized.key, true);
    result.push(normalized);
    index++;
  }
  return result;
}

/** Deterministic serialization of plain option values; returns undefined for functions/custom rng. */
function encodeStable(value: unknown): string | undefined {
  if (value === undefined) {
    return "undefined";
  }
  if (value === null) {
    return "null";
  }
  const type = typeof value;
  if (type === "number") {
    return `n:${String(value)}`;
  }
  if (type === "string") {
    return `s:${JSON.stringify(value)}`;
  }
  if (type === "boolean") {
    return `b:${value ? "1" : "0"}`;
  }
  if (
    type === "function" ||
    type === "symbol" ||
    type === "bigint"
  ) {
    return undefined;
  }
  if (Array.isArray(value)) {
    const parts: string[] = [];
    for (const element of value) {
      const encoded = encodeStable(element);
      if (encoded === undefined) {
        return undefined;
      }
      parts.push(encoded);
    }
    return `a:[${parts.join(",")}]`;
  }
  if (type === "object") {
    const record = value as Record<string, unknown>;
    if (typeof record.next === "function") {
      return undefined;
    }
    const keys = Object.keys(record)
      .filter((key) => record[key] !== undefined)
      .sort();
    const parts: string[] = [];
    for (const key of keys) {
      const encoded = encodeStable(record[key]);
      if (encoded === undefined) {
        return undefined;
      }
      parts.push(`${JSON.stringify(key)}:${encoded}`);
    }
    return `o:{${parts.join(",")}}`;
  }
  return undefined;
}

function cacheKey(method: string, options: unknown): string | undefined {
  const encoded = encodeStable(options);
  return encoded === undefined ? undefined : `${method}|${encoded}`;
}

function recordSize(record: DatasetRecord): number {
  switch (record.kind) {
    case "transactions":
      return record.transactions.length;
    case "points":
      return record.points.length;
    case "vectors":
      return record.items.length;
  }
}

function asLshInput(item: NormalizedLshItem, similarity: LshOptions["similarity"]): LshItem {
  if (similarity === "jaccard") {
    return {
      key: item.key,
      features: item.features as readonly LshFeature[],
    };
  }
  return {
    key: item.key,
    vector: item.vector as readonly number[],
  };
}

/**
 * Stateful A12 data-mining solver. Owns named datasets of transactions, points, and vector items,
 * caches analysis results per dataset version, and delegates each algorithm to the module's
 * stateless functions. Replacing a dataset invalidates all of its cached results.
 */
export class DataMiningSolver extends ContainerBase<DataMiningEntry> {
  private readonly records = new Map<string, DatasetRecord>();

  /** O(1): creates an empty solver. */
  constructor() {
    super();
  }

  /** O(dataset size): inserts a named dataset; duplicate ids throw RangeError. */
  add(id: string, dataset: DataMiningDatasetInput): this {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`dataset ${id} already exists`);
    }
    if (dataset === null || typeof dataset !== "object" || Array.isArray(dataset)) {
      throw new TypeError("dataset must be an object with a kind");
    }
    const record = this.buildRecord(id, dataset, 1);
    this.records.set(id, record);
    this._size = this.records.size;
    this.touch();
    return this;
  }

  /** O(transactions): inserts or replaces a named transaction dataset. */
  addTransactions(
    id: string,
    transactions: Iterable<Iterable<FrequentItem>>,
  ): this {
    return this.add(id, { kind: "transactions", transactions });
  }

  /** O(transactions): replaces or inserts transactions, invalidating cached analyses. */
  setTransactions(
    id: string,
    transactions: Iterable<Iterable<FrequentItem>>,
  ): this {
    return this.replace(id, { kind: "transactions", transactions });
  }

  /** O(points): inserts or replaces a named point dataset. */
  addPoints(
    id: string,
    points: Iterable<DataMiningPoint>,
  ): this {
    return this.add(id, { kind: "points", points });
  }

  /** O(points): replaces or inserts points, invalidating cached analyses. */
  setPoints(
    id: string,
    points: Iterable<DataMiningPoint>,
  ): this {
    return this.replace(id, { kind: "points", points });
  }

  /** O(items): inserts or replaces a named vector-item dataset. */
  addVectors(
    id: string,
    items: Iterable<LshItem>,
  ): this {
    return this.add(id, { kind: "vectors", items });
  }

  /** O(items): replaces or inserts vectors, invalidating cached analyses. */
  setVectors(
    id: string,
    items: Iterable<LshItem>,
  ): this {
    return this.replace(id, { kind: "vectors", items });
  }

  private replace(id: string, dataset: DataMiningDatasetInput): this {
    assertId(id);
    const existing = this.records.get(id);
    if (existing === undefined) {
      return this.add(id, dataset);
    }
    // Validate into a fresh record by adding to a temporary solver-independent path.
    const previousVersion = existing.version;
    const next = this.buildRecord(id, dataset, previousVersion + 1);
    this.records.set(id, next);
    this.touch();
    return this;
  }

  private buildRecord(
    id: string,
    dataset: DataMiningDatasetInput,
    version: number,
  ): DatasetRecord {
    if (dataset.kind === "transactions") {
      return {
        id,
        kind: "transactions",
        version,
        transactions: normalizeTransactions(dataset.transactions).transactions,
        cache: new Map(),
      };
    }
    if (dataset.kind === "points") {
      const points: number[][] = [];
      let index = 0;
      for (const point of dataset.points) {
        if (!Array.isArray(point) || point.length < 1) {
          throw new TypeError(
            `points[${index}] must be a non-empty array of finite numbers`,
          );
        }
        if (index > 0 && point.length !== (points[0] as number[]).length) {
          throw new RangeError("all points must have the same dimensions");
        }
        const copy = new Array<number>(point.length);
        for (let axis = 0; axis < point.length; axis++) {
          const value = point[axis];
          if (typeof value !== "number" || !Number.isFinite(value)) {
            throw new TypeError(
              `points[${index}][${axis}] must be a finite number`,
            );
          }
          copy[axis] = Object.is(value, -0) ? 0 : value;
        }
        points.push(copy);
        index++;
      }
      return {
        id,
        kind: "points",
        version,
        points,
        cache: new Map(),
      };
    }
    if (dataset.kind === "vectors") {
      return {
        id,
        kind: "vectors",
        version,
        items: normalizeStoredVectors(dataset.items),
        cache: new Map(),
      };
    }
    throw new TypeError(
      'dataset.kind must be "transactions", "points", or "vectors"',
    );
  }

  /** O(1): true when a dataset with this id exists. */
  has(id: string): boolean {
    assertId(id);
    return this.records.has(id);
  }

  /** O(1): removes a named dataset and its caches. */
  delete(id: string): boolean {
    assertId(id);
    if (!this.records.delete(id)) {
      return false;
    }
    this._size = this.records.size;
    this.touch();
    return true;
  }

  /** Alias for {@link delete}. */
  remove(id: string): boolean {
    return this.delete(id);
  }

  /** O(1): kind of a named dataset, or undefined when absent. */
  datasetKind(id: string): DataMiningDatasetKind | undefined {
    assertId(id);
    return this.records.get(id)?.kind;
  }

  /** O(n): dataset ids in insertion order. */
  ids(): string[] {
    return [...this.records.keys()];
  }

  /** O(1): snapshot descriptor for a named dataset, or undefined. */
  get(id: string): DataMiningEntry | undefined {
    assertId(id);
    const record = this.records.get(id);
    if (record === undefined) {
      return undefined;
    }
    return { id: record.id, kind: record.kind, size: recordSize(record) };
  }

  /** O(n): snapshot descriptors in insertion order. */
  override toArray(): DataMiningEntry[] {
    return [...this.records.values()].map((record) => ({
      id: record.id,
      kind: record.kind,
      size: recordSize(record),
    }));
  }

  /** O(n) snapshot iterator; throws ConcurrentModificationError after mutation. */
  override [Symbol.iterator](): IterableIterator<DataMiningEntry> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): removes every dataset and cache. */
  override clear(): void {
    this.records.clear();
    this._size = 0;
    this.touch();
  }

  private requireRecord(id: string): DatasetRecord {
    assertId(id);
    const record = this.records.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown dataset ${id}`);
    }
    return record;
  }

  private requireTransactions(id: string): TransactionRecord {
    const record = this.requireRecord(id);
    if (record.kind !== "transactions") {
      throw new TypeError(`dataset ${id} is not a transaction dataset`);
    }
    return record;
  }

  private requirePoints(id: string): PointRecord {
    const record = this.requireRecord(id);
    if (record.kind !== "points") {
      throw new TypeError(`dataset ${id} is not a point dataset`);
    }
    return record;
  }

  private requireVectors(id: string): VectorRecord {
    const record = this.requireRecord(id);
    if (record.kind !== "vectors") {
      throw new TypeError(`dataset ${id} is not a vector dataset`);
    }
    return record;
  }

  /** O(n): defensive copy of stored transactions, or throws for unknown/wrong kind. */
  getTransactions(id: string): FrequentItem[][] {
    return this.requireTransactions(id).transactions.map((transaction) => [
      ...transaction,
    ]);
  }

  /** O(n): defensive copy of stored points. */
  getPoints(id: string): number[][] {
    return this.requirePoints(id).points.map((point) => [...point]);
  }

  /** O(n): defensive copy of stored vector items. */
  getVectors(id: string): LshItem[] {
    return this.requireVectors(id).items.map((item) => ({
      key: item.key,
      ...(item.vector === null
        ? {}
        : { vector: [...item.vector] }),
      ...(item.features === null
        ? {}
        : { features: [...item.features] }),
    }));
  }

  private cached<T>(
    record: DatasetRecord,
    method: string,
    options: unknown,
    compute: () => T,
  ): T {
    const key = cacheKey(method, options);
    if (key === undefined) {
      return compute();
    }
    const entry = record.cache.get(key);
    if (entry !== undefined && entry.version === record.version) {
      return entry.value as T;
    }
    const value = compute();
    record.cache.set(key, { version: record.version, value });
    return value;
  }

  /** O(mining cost) cached: frequent itemsets using `algorithm` (default `"fp-growth"`). */
  frequentItemsets(
    id: string,
    options?: DataMiningFrequentItemsetOptions,
  ): FrequentItemset[] {
    const record = this.requireTransactions(id);
    if (options !== undefined) {
      if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError("options must be an object");
      }
    }
    const algorithm = options?.algorithm ?? "fp-growth";
    if (algorithm !== "fp-growth" && algorithm !== "apriori") {
      throw new RangeError(
        'algorithm must be "fp-growth" or "apriori"',
      );
    }
    return this.cached(record, "frequentItemsets", options, () => {
      const common: FrequentItemsetOptions = {};
      if (options?.minSupport !== undefined) common.minSupport = options.minSupport;
      if (options?.minCount !== undefined) common.minCount = options.minCount;
      if (options?.maxLength !== undefined) common.maxLength = options.maxLength;
      if (algorithm === "apriori") {
        return apriori(record.transactions, {
          ...common,
          ...(options?.branchFactor === undefined
            ? {}
            : { branchFactor: options.branchFactor }),
        });
      }
      return fpGrowth(record.transactions, common);
    });
  }

  /** O(mining cost) cached: Apriori with a hash-tree counter. */
  apriori(
    id: string,
    options?: FrequentItemsetOptions,
  ): FrequentItemset[] {
    const record = this.requireTransactions(id);
    return this.cached(record, "apriori", options, () =>
      apriori(record.transactions, options)
    );
  }

  /** O(mining cost) cached: FP-growth itemset mining. */
  fpGrowth(
    id: string,
    options?: FrequentItemsetOptions,
  ): FrequentItemset[] {
    const record = this.requireTransactions(id);
    return this.cached(record, "fpGrowth", options, () =>
      fpGrowth(record.transactions, options)
    );
  }

  /** O(kMeans cost) cached: k-means over a point dataset. */
  kMeans(id: string, options: KMeansOptions): KMeansResult {
    const record = this.requirePoints(id);
    return this.cached(record, "kMeans", options, () =>
      kMeans(record.points, options)
    );
  }

  /** O(dbscan cost) cached: DBSCAN over a point dataset. */
  dbscan(id: string, options?: DbscanOptions): DbscanResult {
    const record = this.requirePoints(id);
    return this.cached(record, "dbscan", options, () =>
      dbscan(record.points, options)
    );
  }

  /** O(clustering cost) cached: agglomerative clustering over a point dataset. */
  agglomerative(
    id: string,
    options?: AgglomerativeOptions,
  ): AgglomerativeResult {
    const record = this.requirePoints(id);
    return this.cached(record, "agglomerative", options, () =>
      agglomerativeClustering(record.points, options)
    );
  }

  /** O(LSH cost) cached: candidate similar pairs over a vector dataset. */
  similarPairs(
    id: string,
    options?: LshSearchOptions,
  ): LshPair<unknown>[] {
    const record = this.requireVectors(id);
    const similarity = options?.similarity ?? "cosine";
    return this.cached(record, "similarPairs", options, () => {
      const items = record.items.map((item) =>
        asLshInput(item, similarity)
      );
      return localitySensitiveHashing(items, options);
    });
  }

  /** O(LSH cost): builds a fresh LSH index over a vector dataset. */
  buildLshIndex(
    id: string,
    options?: LshOptions,
  ): LshIndex<unknown> {
    const record = this.requireVectors(id);
    const similarity = options?.similarity ?? "cosine";
    const index = new LshIndex<unknown>(options);
    for (const item of record.items) {
      const input = asLshInput(item, similarity);
      const vector = input.vector;
      const features = input.features;
      if (similarity === "jaccard") {
        index.insert(item.key, features as Iterable<LshFeature>);
      } else {
        index.insert(item.key, vector as readonly number[]);
      }
    }
    return index;
  }

  /** O(datasets + cached analyses): validates record shapes, versions, and cache metadata. */
  override validate(): true | string {
    if (this._size !== this.records.size) {
      return `size ${this._size} does not match record count ${this.records.size}`;
    }
    for (const record of this.records.values()) {
      if (typeof record.id !== "string" || record.id.length === 0) {
        return "record id is invalid";
      }
      if (!Number.isInteger(record.version) || record.version < 1) {
        return `dataset ${record.id} has an invalid version`;
      }
      if (record.kind === "transactions") {
        for (const transaction of record.transactions) {
          if (!Array.isArray(transaction)) {
            return `dataset ${record.id} has an invalid transaction`;
          }
          for (const item of transaction) {
            if (
              typeof item !== "string" &&
              !(typeof item === "number" && Number.isFinite(item))
            ) {
              return `dataset ${record.id} has an invalid item`;
            }
          }
        }
      } else if (record.kind === "points") {
        const dimensions = record.points.length > 0
          ? (record.points[0] as number[]).length
          : 0;
        for (const point of record.points) {
          if (!Array.isArray(point) || point.length !== dimensions) {
            return `dataset ${record.id} has a point with the wrong dimensions`;
          }
          for (const coordinate of point) {
            if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
              return `dataset ${record.id} has a non-finite coordinate`;
            }
          }
        }
      } else if (record.kind === "vectors") {
        const seen = new Map<unknown, true>();
        for (const item of record.items) {
          if (item.key === undefined) {
            return `dataset ${record.id} has a vector item without a key`;
          }
          if (seen.has(item.key)) {
            return `dataset ${record.id} has duplicate vector keys`;
          }
          seen.set(item.key, true);
          if (item.vector === null && item.features === null) {
            return `dataset ${record.id} has a vector item without input`;
          }
          if (item.vector !== null) {
            if (!Array.isArray(item.vector) || item.vector.length < 1) {
              return `dataset ${record.id} has an invalid vector`;
            }
            for (const value of item.vector) {
              if (typeof value !== "number" || !Number.isFinite(value)) {
                return `dataset ${record.id} has a non-finite vector coordinate`;
              }
            }
          }
          if (item.features !== null) {
            for (const feature of item.features) {
              if (
                typeof feature !== "string" &&
                !(typeof feature === "number" && Number.isFinite(feature))
              ) {
                return `dataset ${record.id} has an invalid feature`;
              }
            }
          }
        }
      } else {
        return "dataset has an unknown kind";
      }
      for (const [key, entry] of record.cache) {
        if (typeof key !== "string" || key.length === 0) {
          return `dataset ${record.id} has an invalid cache key`;
        }
        if (entry.version !== record.version) {
          return `dataset ${record.id} has a stale cache entry`;
        }
        if (entry.value === undefined) {
          return `dataset ${record.id} cache entry has an undefined value`;
        }
      }
    }
    return true;
  }

  /** O(total dataset size): serializes datasets; caches are derived and not written. */
  override serialize(): string {
    return serializeRecord("DataMiningSolver", {
      datasets: [...this.records.values()].map((record) => {
        if (record.kind === "transactions") {
          return {
            id: record.id,
            kind: record.kind,
            transactions: record.transactions,
          };
        }
        if (record.kind === "points") {
          return {
            id: record.id,
            kind: record.kind,
            points: record.points,
          };
        }
        return {
          id: record.id,
          kind: record.kind,
          items: record.items.map((item) => ({
            key: item.key,
            ...(item.vector === null
              ? {}
              : { vector: [...item.vector] }),
            ...(item.features === null
              ? {}
              : { features: [...item.features] }),
          })),
        };
      }),
    });
  }

  /** O(total dataset size): restores datasets; derived caches rebuild lazily. */
  static deserialize(json: unknown): DataMiningSolver {
    const payload = parseSerialized(json, "DataMiningSolver");
    const solver = new DataMiningSolver();
    const rawDatasets = readArray(payload, "datasets");
    for (let index = 0; index < rawDatasets.length; index++) {
      const raw = readObject(rawDatasets[index], `datasets[${index}]`);
      const id = readString(raw, "id");
      const kind = readString(raw, "kind");
      if (kind === "transactions") {
        const transactions = readArray(raw, "transactions");
        const rows: FrequentItem[][] = [];
        for (let row = 0; row < transactions.length; row++) {
          const values = readArray(
            { row: transactions[row] },
            "row",
          );
          rows.push(values as FrequentItem[]);
        }
        solver.addTransactions(id, rows);
      } else if (kind === "points") {
        const points = readArray(raw, "points");
        const rows: number[][] = [];
        for (let row = 0; row < points.length; row++) {
          const values = readArray({ row: points[row] }, "row");
          rows.push(values as number[]);
        }
        solver.addPoints(id, rows);
      } else if (kind === "vectors") {
        const items = readArray(raw, "items");
        const normalized: LshItem[] = [];
        for (let itemIndex = 0; itemIndex < items.length; itemIndex++) {
          const item = readObject(items[itemIndex], `items[${itemIndex}]`);
          const key = readValue<unknown>(item.key, `items[${itemIndex}].key`);
          const entry: {
            key: unknown;
            vector?: number[];
            features?: LshFeature[];
          } = { key };
          if (item.vector !== undefined) {
            entry.vector = readArray(item, "vector") as number[];
          }
          if (item.features !== undefined) {
            entry.features = readArray(item, "features") as LshFeature[];
          }
          normalized.push(entry);
        }
        solver.addVectors(id, normalized);
      } else {
        throw new TypeError(
          `datasets[${index}].kind is not recognized`,
        );
      }
    }
    const status = solver.validate();
    if (status !== true) {
      throw new TypeError(`Invalid DataMiningSolver payload: ${status}`);
    }
    return solver;
  }
}

/** Aliases matching the naming style of other application solvers. */
export { DataMiningSolver as DataMiningIndex };
export { DataMiningSolver as MiningSolver };
