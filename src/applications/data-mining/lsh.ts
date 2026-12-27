import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readNumber,
  readObject,
  readOptionalInteger,
  readString,
  readValue,
  SeededRandom,
  serializeRecord,
  UnsupportedError,
} from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { HashMap, hashString, mix32 } from "../../hash-tables/index.ts";
import { euclideanDistance } from "../../spatial/index.ts";
import {
  nonNegativeNumber,
  positiveInteger,
  positiveNumber,
} from "./common.ts";
import type {
  LshFeature,
  LshItem,
  LshMetric,
  LshOptions,
  LshPair,
  LshSearchOptions,
} from "./types.ts";

const DEFAULT_SEED = 0x51ed270b;

type Signature = Uint8Array | Uint32Array | Float64Array;

interface StoredRecord {
  readonly vector: number[] | null;
  readonly features: Set<LshFeature> | null;
}

function normalizeVector(
  input: unknown,
  name: string,
): number[] {
  if (!Array.isArray(input)) {
    throw new TypeError(`${name} must be an array of finite numbers`);
  }
  const copy = new Array<number>(input.length);
  for (let index = 0; index < input.length; index++) {
    const value = input[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    copy[index] = Object.is(value, -0) ? 0 : value;
  }
  return copy;
}

function normalizeFeatures(
  input: unknown,
  name: string,
): Set<LshFeature> {
  if (
    input === null ||
    typeof input !== "object" ||
    typeof (input as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof input === "string"
  ) {
    throw new TypeError(`${name} must be an iterable of features`);
  }
  const set = new Set<LshFeature>();
  for (const raw of input as Iterable<unknown>) {
    if (typeof raw === "string") {
      set.add(raw);
    } else if (typeof raw === "number" && Number.isFinite(raw)) {
      set.add(Object.is(raw, -0) ? 0 : raw);
    } else {
      throw new TypeError(
        `${name} features must be strings or finite numbers`,
      );
    }
  }
  return set;
}

function gaussian(rng: RandomSource): number {
  let u1 = rng.next();
  if (!(u1 > 0)) {
    u1 = Number.MIN_VALUE;
  } else if (u1 >= 1) {
    u1 = 1 - Number.EPSILON;
  }
  let u2 = rng.next();
  if (!Number.isFinite(u2)) {
    u2 = 0;
  }
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function featureHash(feature: LshFeature): number {
  if (typeof feature === "string") {
    return hashString(feature);
  }
  return mix32(feature);
}

function cosineSimilarity(left: readonly number[], right: readonly number[]): number {
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index++) {
    const a = left[index] as number;
    const b = right[index] as number;
    dot += a * b;
    leftNorm += a * a;
    rightNorm += b * b;
  }
  if (leftNorm === 0 || rightNorm === 0) {
    return 0;
  }
  const value = dot / Math.sqrt(leftNorm * rightNorm);
  if (value > 1) {
    return 1;
  }
  if (value < -1) {
    return -1;
  }
  return value;
}

function jaccardSets(
  left: ReadonlySet<LshFeature>,
  right: ReadonlySet<LshFeature>,
): number {
  if (left.size === 0 && right.size === 0) {
    return 1;
  }
  const smaller = left.size <= right.size ? left : right;
  const larger = left.size <= right.size ? right : left;
  let intersection = 0;
  for (const feature of smaller) {
    if (larger.has(feature)) {
      intersection++;
    }
  }
  const union = left.size + right.size - intersection;
  return union === 0 ? 1 : intersection / union;
}

function bandBucketKey(
  signature: ArrayLike<number>,
  band: number,
  rows: number,
  bits: boolean,
): string {
  const start = band * rows;
  if (bits) {
    let key = "";
    for (let row = 0; row < rows; row++) {
      key += (signature[start + row] as number) === 0 ? "0" : "1";
    }
    return key;
  }
  let key = "";
  for (let row = 0; row < rows; row++) {
    if (row > 0) {
      key += ",";
    }
    key += String(signature[start + row] as number);
  }
  return key;
}

function signaturesBandEqual(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
  band: number,
  rows: number,
  bits: boolean,
): boolean {
  const start = band * rows;
  if (bits) {
    for (let row = 0; row < rows; row++) {
      if ((left[start + row] as number) !== (right[start + row] as number)) {
        return false;
      }
    }
    return true;
  }
  for (let row = 0; row < rows; row++) {
    if ((left[start + row] as number) !== (right[start + row] as number)) {
      return false;
    }
  }
  return true;
}

function normalizeSimilarity(value: unknown): LshMetric {
  const resolved = value === undefined ? "cosine" : value;
  if (
    resolved !== "cosine" &&
    resolved !== "euclidean" &&
    resolved !== "jaccard"
  ) {
    throw new RangeError(
      'similarity must be "cosine", "euclidean", or "jaccard"',
    );
  }
  return resolved;
}

/** One input for {@link LshIndex.insert}: a numeric vector or an iterable of Jaccard features. */
export type LshVectorInput =
  | readonly number[]
  | Iterable<LshFeature>;

/**
 * Banded locality-sensitive hash index over Part 8 `HashMap` buckets.
 *
 * Signatures have `bands * rows` slots. Cosine similarity uses random hyperplanes (sign bits);
 * Euclidean similarity uses p-stable Gaussian projections bucketed by `floor((a·v + b) / w)`;
 * Jaccard similarity uses minhash over feature sets. Each band of `rows` slots hashes into its own
 * `HashMap`; items colliding in at least one band form a candidate pair. The index stores
 * defensive copies of vectors/feature sets so exact similarities can be verified.
 */
export class LshIndex<T = unknown> extends ContainerBase<T> {
  readonly similarity: LshMetric;
  readonly bands: number;
  readonly rows: number;
  readonly signatureLength: number;
  readonly bucketWidth: number;
  readonly seed: number;
  readonly dimensions: number | undefined;
  private _dimensions: number;
  private readonly tables: Array<HashMap<string, T[]>>;
  private readonly keys: T[] = [];
  private readonly records: StoredRecord[] = [];
  private readonly signatures: Signature[] = [];
  private readonly indexByKey = new Map<T, number>();
  private readonly rng: RandomSource;
  private readonly customRng: boolean;
  private hyperplanes: Float64Array[] | null = null;
  private offsets: Float64Array | null = null;

  constructor(options?: LshOptions) {
    super();
    if (options !== undefined) {
      if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError("LshIndex options must be an object");
      }
    }
    const similarity = normalizeSimilarity(options?.similarity);
    const bands = positiveInteger(options?.bands, "bands", 20);
    const rows = positiveInteger(options?.rows, "rows", 5);
    const bucketWidth = positiveNumber(
      options?.bucketWidth,
      "bucketWidth",
      1,
    );
    if (options?.dimensions !== undefined) {
      if (
        typeof options.dimensions !== "number" ||
        !Number.isInteger(options.dimensions)
      ) {
        throw new TypeError("dimensions must be an integer");
      }
      if (options.dimensions < 1) {
        throw new RangeError("dimensions must be at least 1");
      }
    }
    this.similarity = similarity;
    this.bands = bands;
    this.rows = rows;
    this.signatureLength = bands * rows;
    this.bucketWidth = bucketWidth;
    this.dimensions = options?.dimensions;
    this._dimensions = options?.dimensions ?? -1;
    this.tables = [];
    for (let band = 0; band < bands; band++) {
      this.tables.push(new HashMap<string, T[]>());
    }
    if (options?.rng !== undefined) {
      if (
        options.rng === null ||
        typeof options.rng !== "object" ||
        typeof options.rng.next !== "function"
      ) {
        throw new TypeError("rng must provide next()");
      }
      this.rng = options.rng;
      this.customRng = similarity !== "jaccard";
      this.seed = options.seed ?? DEFAULT_SEED;
    } else {
      const seeded = new SeededRandom(options?.seed ?? DEFAULT_SEED);
      this.rng = seeded;
      this.customRng = false;
      this.seed = seeded.seed;
    }
  }

  private get bits(): boolean {
    return this.similarity === "cosine";
  }

  private ensureNumericHashes(dimensions: number): void {
    if (this.similarity === "jaccard") {
      return;
    }
    if (this.hyperplanes !== null) {
      return;
    }
    if (this.similarity === "cosine") {
      const planes: Float64Array[] = new Array(this.signatureLength);
      for (let slot = 0; slot < this.signatureLength; slot++) {
        const plane = new Float64Array(dimensions);
        for (let axis = 0; axis < dimensions; axis++) {
          plane[axis] = gaussian(this.rng);
        }
        planes[slot] = plane;
      }
      this.hyperplanes = planes;
      return;
    }
    const planes: Float64Array[] = new Array(this.signatureLength);
    const offsets = new Float64Array(this.signatureLength);
    for (let slot = 0; slot < this.signatureLength; slot++) {
      const plane = new Float64Array(dimensions);
      for (let axis = 0; axis < dimensions; axis++) {
        plane[axis] = gaussian(this.rng);
      }
      planes[slot] = plane;
      offsets[slot] = this.rng.next() * this.bucketWidth;
    }
    this.hyperplanes = planes;
    this.offsets = offsets;
  }

  private resolveVector(vector: number[]): void {
    if (this._dimensions === -1) {
      if (vector.length < 1) {
        throw new RangeError("vectors must have at least one dimension");
      }
      this._dimensions = vector.length;
    } else if (vector.length !== this._dimensions) {
      throw new RangeError(
        `vector must have ${this._dimensions} dimensions`,
      );
    }
    this.ensureNumericHashes(this._dimensions);
  }

  private computeSignature(
    record: StoredRecord,
  ): Signature {
    if (this.similarity === "cosine") {
      const vector = record.vector as number[];
      const planes = this.hyperplanes as Float64Array[];
      const signature = new Uint8Array(this.signatureLength);
      for (let slot = 0; slot < this.signatureLength; slot++) {
        const plane = planes[slot] as Float64Array;
        let dot = 0;
        for (let axis = 0; axis < vector.length; axis++) {
          dot += (plane[axis] as number) * (vector[axis] as number);
        }
        signature[slot] = dot >= 0 ? 1 : 0;
      }
      return signature;
    }
    if (this.similarity === "euclidean") {
      const vector = record.vector as number[];
      const planes = this.hyperplanes as Float64Array[];
      const offsets = this.offsets as Float64Array;
      const signature = new Float64Array(this.signatureLength);
      for (let slot = 0; slot < this.signatureLength; slot++) {
        const plane = planes[slot] as Float64Array;
        let dot = 0;
        for (let axis = 0; axis < vector.length; axis++) {
          dot += (plane[axis] as number) * (vector[axis] as number);
        }
        const value =
          (dot + (offsets[slot] as number)) / this.bucketWidth;
        if (!Number.isFinite(value)) {
          throw new RangeError("p-stable projection produced a non-finite hash");
        }
        signature[slot] = Math.floor(value);
      }
      return signature;
    }
    const features = record.features as Set<LshFeature>;
    const signature = new Uint32Array(this.signatureLength);
    if (features.size === 0) {
      signature.fill(0xffff_ffff);
      return signature;
    }
    const hashes: number[] = [];
    for (const feature of features) {
      hashes.push(featureHash(feature));
    }
    const baseSeed = this.seed >>> 0;
    for (let slot = 0; slot < this.signatureLength; slot++) {
      const slotSeed = (baseSeed + Math.imul(slot + 1, 0x9e3779b1)) >>> 0;
      let minimum = 0xffff_ffff;
      for (const hash of hashes) {
        const mixed = mix32((hash ^ slotSeed) >>> 0);
        if (mixed < minimum) {
          minimum = mixed;
        }
      }
      signature[slot] = minimum;
    }
    return signature;
  }

  private normalizeInput(input: unknown): StoredRecord {
    if (this.similarity === "jaccard") {
      return {
        vector: null,
        features: normalizeFeatures(input, "features"),
      };
    }
    const vector = normalizeVector(input, "vector");
    this.resolveVector(vector);
    return { vector, features: null };
  }

  private recordFromItem(item: LshItem<T>): StoredRecord {
    if (this.similarity === "jaccard") {
      const features = item.features ?? item.set;
      if (features === undefined) {
        throw new TypeError(
          'a Jaccard LSH item must provide "features" or "set"',
        );
      }
      return {
        vector: null,
        features: normalizeFeatures(features, "item.features"),
      };
    }
    if (item.vector === undefined) {
      throw new TypeError(
        `a ${this.similarity} LSH item must provide "vector"`,
      );
    }
    const vector = normalizeVector(item.vector, "item.vector");
    this.resolveVector(vector);
    return { vector, features: null };
  }

  /**
   * O(bands + L·d or L·features): inserts one key and its input, updating every band table.
   * Duplicate keys and dimension mismatches throw RangeError.
   */
  insert(key: T, input: LshVectorInput): this {
    assertDefined(key, "key");
    if (this.indexByKey.has(key)) {
      throw new RangeError("duplicate LshIndex key");
    }
    const record = this.normalizeInput(input);
    const signature = this.computeSignature(record);
    const index = this.keys.length;
    this.keys.push(key);
    this.records.push(record);
    this.signatures.push(signature);
    this.indexByKey.set(key, index);
    for (let band = 0; band < this.bands; band++) {
      const bucketKey = bandBucketKey(
        signature,
        band,
        this.rows,
        this.bits,
      );
      const table = this.tables[band] as HashMap<string, T[]>;
      const bucket = table.get(bucketKey);
      if (bucket === undefined) {
        table.set(bucketKey, [key]);
      } else {
        bucket.push(key);
      }
    }
    this._size = this.keys.length;
    this.touch();
    return this;
  }

  /** Inserts a key together with an `LshItem` descriptor. */
  insertItem(item: LshItem<T>): this {
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError("LshItem must be an object with a key");
    }
    assertDefined(item.key, "item.key");
    if (this.indexByKey.has(item.key)) {
      throw new RangeError("duplicate LshIndex key");
    }
    const record = this.recordFromItem(item);
    const signature = this.computeSignature(record);
    const index = this.keys.length;
    this.keys.push(item.key);
    this.records.push(record);
    this.signatures.push(signature);
    this.indexByKey.set(item.key, index);
    for (let band = 0; band < this.bands; band++) {
      const bucketKey = bandBucketKey(
        signature,
        band,
        this.rows,
        this.bits,
      );
      const table = this.tables[band] as HashMap<string, T[]>;
      const bucket = table.get(bucketKey);
      if (bucket === undefined) {
        table.set(bucketKey, [item.key]);
      } else {
        bucket.push(item.key);
      }
    }
    this._size = this.keys.length;
    this.touch();
    return this;
  }

  /** O(bands + L·d or L·features): keys sharing at least one band bucket with the query input. */
  query(input: LshVectorInput): T[] {
    const record = this.normalizeInput(input);
    const signature = this.computeSignature(record);
    const found = new Set<number>();
    for (let band = 0; band < this.bands; band++) {
      const bucketKey = bandBucketKey(
        signature,
        band,
        this.rows,
        this.bits,
      );
      const bucket = (this.tables[band] as HashMap<string, T[]>).get(
        bucketKey,
      );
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
    return [...found]
      .sort((left, right) => left - right)
      .map((index) => this.keys[index] as T);
  }

  /** O(bands · bucket pairs): unique candidate pairs in insertion order. */
  candidatePairs(): Array<[T, T]> {
    const pairs = new Map<string, readonly [number, number]>();
    for (let band = 0; band < this.bands; band++) {
      const table = this.tables[band] as HashMap<string, T[]>;
      for (const [, bucket] of table.toArray()) {
        for (let left = 0; left < bucket.length; left++) {
          const leftIndex = this.indexByKey.get(
            bucket[left] as T,
          ) as number;
          for (let right = left + 1; right < bucket.length; right++) {
            const rightIndex = this.indexByKey.get(
              bucket[right] as T,
            ) as number;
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
      .map(([low, high]) => [
        this.keys[low] as T,
        this.keys[high] as T,
      ]);
  }

  private indexOf(key: T): number {
    const index = this.indexByKey.get(key);
    if (index === undefined) {
      throw new RangeError("key is not present in the LSH index");
    }
    return index;
  }

  /** O(bands · rows): number of bands whose signature slots agree for two stored keys. */
  matchingBands(leftKey: T, rightKey: T): number {
    const leftIndex = this.indexOf(leftKey);
    const rightIndex = this.indexOf(rightKey);
    const left = this.signatures[leftIndex] as Signature;
    const right = this.signatures[rightIndex] as Signature;
    let count = 0;
    for (let band = 0; band < this.bands; band++) {
      if (
        signaturesBandEqual(
          left,
          right,
          band,
          this.rows,
          this.bits,
        )
      ) {
        count++;
      }
    }
    return count;
  }

  /** O(d) or O(features): exact metric-appropriate similarity for two stored keys. */
  exactSimilarity(leftKey: T, rightKey: T): number {
    const left = this.records[this.indexOf(leftKey)] as StoredRecord;
    const right = this.records[this.indexOf(rightKey)] as StoredRecord;
    if (this.similarity === "cosine") {
      return cosineSimilarity(
        left.vector as number[],
        right.vector as number[],
      );
    }
    if (this.similarity === "euclidean") {
      const distance = euclideanDistance(
        left.vector as number[],
        right.vector as number[],
      );
      return 1 / (1 + distance);
    }
    return jaccardSets(
      left.features as Set<LshFeature>,
      right.features as Set<LshFeature>,
    );
  }

  /** O(d) or O(features): exact dissimilarity (Euclidean distance or `1 - similarity`). */
  exactDistance(leftKey: T, rightKey: T): number {
    const left = this.records[this.indexOf(leftKey)] as StoredRecord;
    const right = this.records[this.indexOf(rightKey)] as StoredRecord;
    if (this.similarity === "euclidean") {
      return euclideanDistance(
        left.vector as number[],
        right.vector as number[],
      );
    }
    return 1 - this.exactSimilarity(leftKey, rightKey);
  }

  /** O(1) snapshot copy of keys in insertion order. */
  override toArray(): T[] {
    return [...this.keys];
  }

  /** Alias for {@link toArray}. */
  keysSnapshot(): T[] {
    return [...this.keys];
  }

  /** O(1) snapshot iterator; throws ConcurrentModificationError after mutation. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n + bands) clears all items and band tables; dimensions stay fixed once inferred. */
  override clear(): void {
    for (const table of this.tables) {
      table.clear();
    }
    this.keys.length = 0;
    this.records.length = 0;
    this.signatures.length = 0;
    this.indexByKey.clear();
    this._size = 0;
    this.touch();
  }

  /** O(bands · n): checks tables, signature lengths, signatures, records, and bucket keys. */
  override validate(): true | string {
    if (this._size !== this.keys.length) {
      return "size does not match key count";
    }
    if (this.tables.length !== this.bands) {
      return "band table count does not match bands";
    }
    if (this.signatureLength !== this.bands * this.rows) {
      return "signature length does not match bands * rows";
    }
    if (
      this.records.length !== this.keys.length ||
      this.signatures.length !== this.keys.length
    ) {
      return "keys, records, and signatures have different lengths";
    }
    if (this.indexByKey.size !== this.keys.length) {
      return "key index size does not match items";
    }
    if (this.similarity !== "jaccard" && this._dimensions !== -1) {
      if (this.hyperplanes === null) {
        if (this.keys.length > 0) {
          return "numeric hash projections are missing";
        }
      } else {
        if (this.hyperplanes.length !== this.signatureLength) {
          return "numeric hash projections have the wrong count";
        }
        for (const plane of this.hyperplanes) {
          if (plane.length !== this._dimensions) {
            return "projection dimension does not match vectors";
          }
        }
        if (
          this.similarity === "euclidean" &&
          (this.offsets === null ||
            this.offsets.length !== this.signatureLength)
        ) {
          return "Euclidean projection offsets are missing";
        }
      }
    }
    for (let index = 0; index < this.keys.length; index++) {
      const record = this.records[index] as StoredRecord;
      if (this.similarity === "jaccard") {
        if (record.features === null || record.vector !== null) {
          return `record ${index} does not hold a feature set`;
        }
        for (const feature of record.features) {
          if (
            typeof feature !== "string" &&
            !(typeof feature === "number" && Number.isFinite(feature))
          ) {
            return `record ${index} holds an invalid feature`;
          }
        }
      } else {
        if (record.vector === null || record.features !== null) {
          return `record ${index} does not hold a vector`;
        }
        if (
          this._dimensions !== -1 &&
          record.vector.length !== this._dimensions
        ) {
          return `record ${index} has the wrong dimension`;
        }
        for (const value of record.vector) {
          if (typeof value !== "number" || !Number.isFinite(value)) {
            return `record ${index} holds a non-finite coordinate`;
          }
        }
      }
      const signature = this.signatures[index] as Signature;
      if (signature.length !== this.signatureLength) {
        return `signature ${index} has the wrong length`;
      }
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
            this.signatures[index] as Signature,
            band,
            this.rows,
            this.bits,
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

  /** O(n · (d or features)): serializes options and stored inputs; caches are derived. */
  override serialize(): string {
    if (this.customRng) {
      throw new UnsupportedError(
        "LshIndex with a custom rng cannot be serialized",
      );
    }
    return serializeRecord("LshIndex", {
      options: {
        similarity: this.similarity,
        bands: this.bands,
        rows: this.rows,
        seed: this.seed,
        bucketWidth: this.bucketWidth,
        dimensions: this.dimensions,
      },
      items: this.keys.map((key, index) => {
        const record = this.records[index] as StoredRecord;
        if (this.similarity === "jaccard") {
          return {
            key,
            features: [...(record.features as Set<LshFeature>)],
          };
        }
        return {
          key,
          vector: [...(record.vector as number[])],
        };
      }),
    });
  }

  /** O(n · (d or features)): restores an index and validates its structure. */
  static deserialize<T>(json: unknown): LshIndex<T> {
    const record = parseSerialized(json, "LshIndex");
    const rawOptions = readObject(record.options, "options");
    const options: LshOptions = {
      similarity: normalizeSimilarity(
        rawOptions.similarity === undefined
          ? undefined
          : readString(rawOptions, "similarity"),
      ),
      bands: readInteger(rawOptions, "bands"),
      rows: readInteger(rawOptions, "rows"),
      seed: readNumber(rawOptions, "seed"),
      bucketWidth: readNumber(rawOptions, "bucketWidth"),
    };
    const dimensions = readOptionalInteger(rawOptions, "dimensions");
    if (dimensions !== undefined) {
      options.dimensions = dimensions;
    }
    const index = new LshIndex<T>(options);
    const rawItems = readArray(record, "items");
    for (let position = 0; position < rawItems.length; position++) {
      const item = readObject(rawItems[position], `items[${position}]`);
      const key = readValue<T>(item.key, `items[${position}].key`);
      if (index.similarity === "jaccard") {
        const features = readArray(item, "features");
        index.insert(key, features as LshFeature[]);
      } else {
        const vector = readArray(item, "vector");
        index.insert(key, vector as number[]);
      }
    }
    const status = index.validate();
    if (status !== true) {
      throw new TypeError(`Invalid LshIndex payload: ${status}`);
    }
    return index;
  }
}

/**
 * Builds an LSH index over `items`, collects candidate pairs, and optionally computes exact
 * similarities/distances and applies `minSimilarity`/`maxDistance` filters.
 */
export function localitySensitiveHashing<T>(
  items: Iterable<LshItem<T>>,
  options?: LshSearchOptions,
): LshPair<T>[] {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  const verify = options?.verify ?? true;
  if (!verify && (options?.minSimilarity !== undefined || options?.maxDistance !== undefined)) {
    throw new RangeError(
      "minSimilarity and maxDistance require verify to be true",
    );
  }
  let minSimilarity: number | undefined;
  let maxDistance: number | undefined;
  if (options?.minSimilarity !== undefined) {
    if (
      typeof options.minSimilarity !== "number" ||
      !Number.isFinite(options.minSimilarity)
    ) {
      throw new TypeError("minSimilarity must be a finite number");
    }
    minSimilarity = options.minSimilarity;
  }
  if (options?.maxDistance !== undefined) {
    maxDistance = nonNegativeNumber(
      options.maxDistance,
      "maxDistance",
      Number.POSITIVE_INFINITY,
    );
  }
  if (
    items === null ||
    typeof items !== "object" ||
    typeof (items as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof items === "string"
  ) {
    throw new TypeError("items must be an iterable of LshItem objects");
  }
  const index = new LshIndex<T>(options);
  for (const item of items) {
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError("items must contain LshItem objects");
    }
    index.insertItem(item);
  }
  const pairs: LshPair<T>[] = [];
  for (const [a, b] of index.candidatePairs()) {
    const bandMatches = index.matchingBands(a, b);
    if (!verify) {
      pairs.push({ a, b, bandMatches });
      continue;
    }
    const similarity = index.exactSimilarity(a, b);
    const distance = index.exactDistance(a, b);
    if (minSimilarity !== undefined && similarity < minSimilarity) {
      continue;
    }
    if (maxDistance !== undefined && distance > maxDistance) {
      continue;
    }
    pairs.push({ a, b, bandMatches, similarity, distance });
  }
  return pairs;
}

/** Alias for {@link localitySensitiveHashing}. */
export const lshPairs = localitySensitiveHashing;

/** Returns only the candidate key pairs (without exact verification) for `items`. */
export function lshCandidatePairs<T>(
  items: Iterable<LshItem<T>>,
  options?: LshOptions,
): Array<[T, T]> {
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
  }
  if (
    items === null ||
    typeof items !== "object" ||
    typeof (items as Iterable<unknown>)[Symbol.iterator] !== "function" ||
    typeof items === "string"
  ) {
    throw new TypeError("items must be an iterable of LshItem objects");
  }
  const index = new LshIndex<T>(options);
  for (const item of items) {
    if (item === null || typeof item !== "object" || Array.isArray(item)) {
      throw new TypeError("items must contain LshItem objects");
    }
    index.insertItem(item);
  }
  return index.candidatePairs();
}

/** Alias for {@link LshIndex.deserialize}. */
export function deserializeLshIndex<T>(json: unknown): LshIndex<T> {
  return LshIndex.deserialize<T>(json);
}

/** Re-exported feature type alias for LSH helpers. */
export type { LshFeature, LshMetric };
