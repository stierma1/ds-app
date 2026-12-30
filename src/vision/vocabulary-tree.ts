import {
  ContainerBase,
  UnsupportedError,
  assertDefined,
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
} from "../core/index.ts";
import { SeededRandom } from "../core/index.ts";
import { BinaryHeap } from "../heaps/binary-heap.ts";
import { HashMap } from "../hash-tables/separate-chaining.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
} from "./features.ts";
import {
  assertArrayLike,
  assertInteger,
  assertNonNegativeInteger,
  assertOptionsObject,
  assertPositiveInteger,
} from "./descriptor-index-base.ts";
import type { VocabularyTreeOptions } from "./descriptor-index-types.ts";
import { kmeansBinary, kmeansFloat, squaredDistance } from "./kmeans.ts";

interface QueryResult<ImageId> {
  id: ImageId;
  score: number;
  order: number;
}

function compareWorstResult<ImageId>(
  a: QueryResult<ImageId>,
  b: QueryResult<ImageId>,
): number {
  return a.score - b.score || b.order - a.order;
}

function idfValue(imageCount: number, wordCount: number): number {
  if (imageCount <= 0) {
    return 0;
  }
  return Math.log(imageCount / Math.max(1, wordCount));
}

export class VocabularyTree<ImageId = string> extends ContainerBase<ImageId> {
  private readonly _branching: number;
  private readonly _depth: number;
  private readonly _metric: "l2" | "hamming";
  private readonly _seed: number;
  private readonly _words: number;
  private _trained = false;
  private _dimensions = 0;
  private _wordsPerDescriptor = 0;
  private _floatLevels: Float64Array[] | undefined;
  private _binaryLevels: Uint32Array[] | undefined;
  private _images = new HashMap<ImageId, Map<number, number>>();
  private _inverted = new HashMap<number, HashMap<ImageId, number>>();
  private _order: ImageId[] = [];
  private _norms = new HashMap<ImageId, number>();
  private _normsDirty = true;

  constructor(options: VocabularyTreeOptions) {
    super();
    const input = assertOptionsObject(options);
    if (input.branching === undefined) {
      throw new TypeError("branching is required");
    }
    if (input.depth === undefined) {
      throw new TypeError("depth is required");
    }
    this._branching = assertPositiveInteger(input.branching, "branching");
    this._depth = assertPositiveInteger(input.depth, "depth");
    const metric = input.metric === undefined ? "l2" : input.metric;
    if (metric !== "l2" && metric !== "hamming") {
      throw new TypeError("metric must be 'l2' or 'hamming'");
    }
    this._metric = metric;
    this._seed =
      input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
    let words = 1;
    for (let level = 0; level < this._depth; level++) {
      words *= this._branching;
      if (!Number.isSafeInteger(words)) {
        throw new RangeError("branching^depth is too large");
      }
    }
    this._words = words;
  }

  get words(): number {
    return this._words;
  }

  get branching(): number {
    return this._branching;
  }

  get depth(): number {
    return this._depth;
  }

  get metric(): "l2" | "hamming" {
    return this._metric;
  }

  get dimensions(): number {
    return this._dimensions;
  }

  private _clearImages(): void {
    this._images = new HashMap<ImageId, Map<number, number>>();
    this._inverted = new HashMap<number, HashMap<ImageId, number>>();
    this._order = [];
    this._norms = new HashMap<ImageId, number>();
    this._normsDirty = true;
    this._size = 0;
  }

  train(
    sample: DescriptorMatrix | BinaryDescriptorSet,
    options: { iterations?: number } = {},
  ): void {
    const input = assertOptionsObject(options);
    const iterations =
      input.iterations === undefined
        ? 10
        : assertPositiveInteger(input.iterations, "iterations");
    const rng = new SeededRandom(this._seed);
    if (this._metric === "l2") {
      if (!(sample instanceof DescriptorMatrix)) {
        throw new TypeError("sample must be a DescriptorMatrix");
      }
      if (sample.size === 0) {
        throw new RangeError("sample must not be empty");
      }
      const dimensions = sample.dimensions;
      const count = sample.size;
      const points = new Float64Array(count * dimensions);
      for (let index = 0; index < count; index++) {
        const row = sample.row(index);
        for (let dimension = 0; dimension < dimensions; dimension++) {
          const value = row[dimension] as number;
          if (!Number.isFinite(value)) {
            throw new TypeError("sample components must be finite");
          }
          points[index * dimensions + dimension] = value;
        }
      }
      const levels: Float64Array[] = [];
      let groups: number[][] = [
        Array.from({ length: count }, (_, index) => index),
      ];
      for (let level = 0; level < this._depth; level++) {
        const nodesAtLevel = groups.length;
        const levelCentroids = new Float64Array(
          nodesAtLevel * this._branching * dimensions,
        );
        const nextGroups: number[][] = [];
        for (let node = 0; node < nodesAtLevel; node++) {
          const group = groups[node] as number[];
          const centroidsOffset = node * this._branching * dimensions;
          const childGroups: number[][] = Array.from(
            { length: this._branching },
            () => [],
          );
          if (group.length > 0) {
            const subset = new Float64Array(group.length * dimensions);
            for (let index = 0; index < group.length; index++) {
              const pointOffset = (group[index] as number) * dimensions;
              for (let dimension = 0; dimension < dimensions; dimension++) {
                subset[index * dimensions + dimension] = points[
                  pointOffset + dimension
                ] as number;
              }
            }
            const centroids = kmeansFloat(
              subset,
              group.length,
              dimensions,
              this._branching,
              iterations,
              rng,
            );
            levelCentroids.set(centroids, centroidsOffset);
            for (let index = 0; index < group.length; index++) {
              let bestChild = 0;
              let bestDistance = Number.POSITIVE_INFINITY;
              for (let child = 0; child < this._branching; child++) {
                const distance = squaredDistance(
                  subset,
                  index * dimensions,
                  centroids,
                  child * dimensions,
                  dimensions,
                );
                if (distance < bestDistance) {
                  bestDistance = distance;
                  bestChild = child;
                  if (distance === 0) {
                    break;
                  }
                }
              }
              (childGroups[bestChild] as number[]).push(
                group[index] as number,
              );
            }
          }
          for (const childGroup of childGroups) {
            nextGroups.push(childGroup);
          }
        }
        levels.push(levelCentroids);
        groups = nextGroups;
      }
      this._floatLevels = levels;
      this._binaryLevels = undefined;
      this._dimensions = dimensions;
      this._wordsPerDescriptor = 0;
      this._trained = true;
    } else {
      if (!(sample instanceof BinaryDescriptorSet)) {
        throw new TypeError("sample must be a BinaryDescriptorSet");
      }
      if (sample.size === 0) {
        throw new RangeError("sample must not be empty");
      }
      const bits = sample.bits;
      const words = sample.wordsPerDescriptor;
      const count = sample.size;
      const points = new Uint32Array(count * words);
      for (let index = 0; index < count; index++) {
        const row = sample.row(index);
        for (let word = 0; word < words; word++) {
          points[index * words + word] = row[word] as number;
        }
      }
      const levels: Uint32Array[] = [];
      let groups: number[][] = [
        Array.from({ length: count }, (_, index) => index),
      ];
      for (let level = 0; level < this._depth; level++) {
        const nodesAtLevel = groups.length;
        const levelCentroids = new Uint32Array(
          nodesAtLevel * this._branching * words,
        );
        const nextGroups: number[][] = [];
        for (let node = 0; node < nodesAtLevel; node++) {
          const group = groups[node] as number[];
          const centroidsOffset = node * this._branching * words;
          const childGroups: number[][] = Array.from(
            { length: this._branching },
            () => [],
          );
          if (group.length > 0) {
            const subset = new Uint32Array(group.length * words);
            for (let index = 0; index < group.length; index++) {
              const pointOffset = (group[index] as number) * words;
              for (let word = 0; word < words; word++) {
                subset[index * words + word] = points[
                  pointOffset + word
                ] as number;
              }
            }
            const centroids = kmeansBinary(
              subset,
              group.length,
              words,
              this._branching,
              iterations,
              rng,
            );
            levelCentroids.set(centroids, centroidsOffset);
            for (let index = 0; index < group.length; index++) {
              let bestChild = 0;
              let bestDistance = Number.POSITIVE_INFINITY;
              for (let child = 0; child < this._branching; child++) {
                let distance = 0;
                const centroidOffset = child * words;
                for (let word = 0; word < words; word++) {
                  distance += hammingWord(
                    (subset[index * words + word] as number) ^
                      (centroids[centroidOffset + word] as number),
                  );
                }
                if (distance < bestDistance) {
                  bestDistance = distance;
                  bestChild = child;
                  if (distance === 0) {
                    break;
                  }
                }
              }
              (childGroups[bestChild] as number[]).push(
                group[index] as number,
              );
            }
          }
          for (const childGroup of childGroups) {
            nextGroups.push(childGroup);
          }
        }
        levels.push(levelCentroids);
        groups = nextGroups;
      }
      this._binaryLevels = levels;
      this._floatLevels = undefined;
      this._dimensions = bits;
      this._wordsPerDescriptor = words;
      this._trained = true;
    }
    this._clearImages();
    this.touch();
  }

  private _requireTrained(): void {
    if (!this._trained) {
      throw new UnsupportedError("VocabularyTree must be trained first");
    }
  }

  private _validateFloatDescriptor(descriptor: unknown): Float64Array {
    const source = assertArrayLike(descriptor, "descriptor");
    if (source.length !== this._dimensions) {
      throw new RangeError(
        `descriptor must have length ${this._dimensions}`,
      );
    }
    const copy = new Float64Array(this._dimensions);
    for (let index = 0; index < this._dimensions; index++) {
      const value = source[index] as number;
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError(`descriptor[${index}] must be a finite number`);
      }
      copy[index] = value;
    }
    return copy;
  }

  private _validateBinaryDescriptor(descriptor: unknown): Uint32Array {
    const source = assertArrayLike(descriptor, "descriptor");
    const words = this._wordsPerDescriptor;
    const length = source.length;
    if (source instanceof Uint32Array && length === words) {
      return new Uint32Array(source);
    }
    if (length === this._dimensions) {
      for (let bit = 0; bit < this._dimensions; bit++) {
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
      `descriptor must have length ${this._dimensions} (bits) or ${words} (words)`,
    );
  }

  private _quantizePrepared(descriptor: Float64Array | Uint32Array): number {
    let word = 0;
    if (this._metric === "l2") {
      const vector = descriptor as Float64Array;
      const dimensions = this._dimensions;
      const levels = this._floatLevels as Float64Array[];
      for (let level = 0; level < this._depth; level++) {
        const centroids = levels[level] as Float64Array;
        const base = word * this._branching * dimensions;
        let bestChild = 0;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (let child = 0; child < this._branching; child++) {
          const distance = squaredDistance(
            vector,
            0,
            centroids,
            base + child * dimensions,
            dimensions,
          );
          if (distance < bestDistance) {
            bestDistance = distance;
            bestChild = child;
            if (distance === 0) {
              break;
            }
          }
        }
        word = word * this._branching + bestChild;
      }
      return word;
    }
    const vector = descriptor as Uint32Array;
    const words = this._wordsPerDescriptor;
    const levels = this._binaryLevels as Uint32Array[];
    for (let level = 0; level < this._depth; level++) {
      const centroids = levels[level] as Uint32Array;
      const base = word * this._branching * words;
      let bestChild = 0;
      let bestDistance = Number.POSITIVE_INFINITY;
      for (let child = 0; child < this._branching; child++) {
        const offset = base + child * words;
        let distance = 0;
        for (let index = 0; index < words; index++) {
          distance += hammingWord(
            (vector[index] as number) ^ (centroids[offset + index] as number),
          );
        }
        if (distance < bestDistance) {
          bestDistance = distance;
          bestChild = child;
          if (distance === 0) {
            break;
          }
        }
      }
      word = word * this._branching + bestChild;
    }
    return word;
  }

  quantize(descriptor: ArrayLike<number> | Uint32Array): number {
    this._requireTrained();
    const prepared =
      this._metric === "l2"
        ? this._validateFloatDescriptor(descriptor)
        : this._validateBinaryDescriptor(descriptor);
    return this._quantizePrepared(prepared);
  }

  bagOfWords(
    descriptors: DescriptorMatrix | BinaryDescriptorSet,
  ): Map<number, number> {
    this._requireTrained();
    const counts = new Map<number, number>();
    if (this._metric === "l2") {
      if (!(descriptors instanceof DescriptorMatrix)) {
        throw new TypeError("descriptors must be a DescriptorMatrix");
      }
      if (descriptors.dimensions !== this._dimensions) {
        throw new RangeError("descriptor dimensions must match");
      }
      for (let index = 0; index < descriptors.size; index++) {
        const prepared = this._validateFloatDescriptor(
          descriptors.row(index),
        );
        const word = this._quantizePrepared(prepared);
        counts.set(word, (counts.get(word) ?? 0) + 1);
      }
    } else {
      if (!(descriptors instanceof BinaryDescriptorSet)) {
        throw new TypeError("descriptors must be a BinaryDescriptorSet");
      }
      if (descriptors.bits !== this._dimensions) {
        throw new RangeError("descriptor bit lengths must match");
      }
      for (let index = 0; index < descriptors.size; index++) {
        const prepared = this._validateBinaryDescriptor(
          descriptors.row(index),
        );
        const word = this._quantizePrepared(prepared);
        counts.set(word, (counts.get(word) ?? 0) + 1);
      }
    }
    return counts;
  }

  addImage(
    id: ImageId,
    descriptors: DescriptorMatrix | BinaryDescriptorSet,
  ): void {
    assertDefined(id, "id");
    this._requireTrained();
    const counts = this.bagOfWords(descriptors);
    const existing = this._images.get(id);
    if (existing !== undefined) {
      for (const word of existing.keys()) {
        const postings = this._inverted.get(word);
        if (postings === undefined) {
          continue;
        }
        postings.delete(id);
        if (postings.size === 0) {
          this._inverted.delete(word);
        }
      }
    } else {
      this._order.push(id);
      this._size++;
    }
    this._images.set(id, counts);
    for (const [word, tf] of counts) {
      let postings = this._inverted.get(word);
      if (postings === undefined) {
        postings = new HashMap<ImageId, number>();
        this._inverted.set(word, postings);
      }
      postings.set(id, tf);
    }
    this._normsDirty = true;
    this.touch();
  }

  removeImage(id: ImageId): boolean {
    const counts = this._images.get(id);
    if (counts === undefined) {
      return false;
    }
    for (const word of counts.keys()) {
      const postings = this._inverted.get(word);
      if (postings === undefined) {
        continue;
      }
      postings.delete(id);
      if (postings.size === 0) {
        this._inverted.delete(word);
      }
    }
    this._images.delete(id);
    const position = this._order.indexOf(id);
    if (position >= 0) {
      this._order.splice(position, 1);
    }
    this._size--;
    this._normsDirty = true;
    this.touch();
    return true;
  }

  private _ensureNorms(): void {
    if (!this._normsDirty) {
      return;
    }
    this._norms = new HashMap<ImageId, number>();
    const imageCount = this._size;
    for (const id of this._order) {
      const counts = this._images.get(id) as Map<number, number>;
      let norm = 0;
      for (const [word, tf] of counts) {
        const postings = this._inverted.get(word);
        const wordCount = postings === undefined ? 0 : postings.size;
        norm += tf * idfValue(imageCount, wordCount);
      }
      this._norms.set(id, norm);
    }
    this._normsDirty = false;
  }

  query(
    descriptors: DescriptorMatrix | BinaryDescriptorSet,
    k: number,
  ): { id: ImageId; score: number }[] {
    this._requireTrained();
    const limit = assertNonNegativeInteger(k, "k");
    if (limit === 0) {
      return [];
    }
    const counts = this.bagOfWords(descriptors);
    if (counts.size === 0 || this._size === 0) {
      return [];
    }
    this._ensureNorms();
    const imageCount = this._size;
    const queryWeights = new Map<number, number>();
    let queryNorm = 0;
    for (const [word, tf] of counts) {
      const postings = this._inverted.get(word);
      const wordCount = postings === undefined ? 0 : postings.size;
      const weight = tf * idfValue(imageCount, wordCount);
      queryWeights.set(word, weight);
      queryNorm += weight;
    }
    if (queryNorm > 0) {
      for (const [word, weight] of queryWeights) {
        queryWeights.set(word, weight / queryNorm);
      }
    } else {
      for (const word of queryWeights.keys()) {
        queryWeights.set(word, 0);
      }
    }
    const overlaps = new Map<ImageId, number>();
    for (const [word, queryWeight] of queryWeights) {
      const postings = this._inverted.get(word);
      if (postings === undefined) {
        continue;
      }
      const wordCount = postings.size;
      const idf = idfValue(imageCount, wordCount);
      for (const [id, tf] of postings) {
        const norm = this._norms.get(id) ?? 0;
        const weight = norm > 0 ? (tf * idf) / norm : 0;
        const overlap = Math.min(queryWeight, weight);
        overlaps.set(id, (overlaps.get(id) ?? 0) + overlap);
      }
    }
    const queryL1 = queryNorm > 0 ? 1 : 0;
    const scores = new Map<ImageId, number>();
    for (const id of this._order) {
      const norm = this._norms.get(id) ?? 0;
      const imageL1 = norm > 0 ? 1 : 0;
      const overlap = overlaps.get(id) ?? 0;
      const distance = queryL1 + imageL1 - 2 * overlap;
      let score = 2 - distance;
      if (score < 0) {
        score = 0;
      } else if (score > 2) {
        score = 2;
      }
      scores.set(id, score);
    }
    const heap = new BinaryHeap<QueryResult<ImageId>>(compareWorstResult);
    for (let order = 0; order < this._order.length; order++) {
      const id = this._order[order] as ImageId;
      const score = scores.get(id) as number;
      const candidate: QueryResult<ImageId> = { id, score, order };
      if (heap.size < limit) {
        heap.push(candidate);
      } else {
        const worst = heap.peek() as QueryResult<ImageId>;
        if (
          score > worst.score ||
          (score === worst.score && order < worst.order)
        ) {
          heap.pop();
          heap.push(candidate);
        }
      }
    }
    const results = heap.toArray().sort(
      (a, b) => b.score - a.score || a.order - b.order,
    );
    return results.map((entry) => ({ id: entry.id, score: entry.score }));
  }

  override clear(): void {
    this._clearImages();
    this.touch();
  }

  toArray(): ImageId[] {
    return this._order.slice();
  }

  [Symbol.iterator](): IterableIterator<ImageId> {
    return this.snapshotIterator(this.toArray());
  }

  override serialize(): string {
    const order = this._order.slice();
    const postings: Array<[number, Array<[ImageId, number]>]> = [];
    for (const [word, postingsMap] of this._inverted) {
      postings.push([
        word,
        Array.from(postingsMap.entries()),
      ]);
    }
    postings.sort((a, b) => a[0] - b[0]);
    return serializeRecord("VocabularyTree", {
      branching: this._branching,
      depth: this._depth,
      metric: this._metric,
      seed: this._seed,
      words: this._words,
      trained: this._trained,
      dimensions: this._dimensions,
      wordsPerDescriptor: this._wordsPerDescriptor,
      floatLevels:
        this._floatLevels === undefined
          ? null
          : this._floatLevels.map((level) => Array.from(level)),
      binaryLevels:
        this._binaryLevels === undefined
          ? null
          : this._binaryLevels.map((level) => Array.from(level)),
      order,
      postings,
    });
  }

  static deserialize<ImageId = string>(
    json: unknown,
  ): VocabularyTree<ImageId> {
    const record = parseSerialized(json, "VocabularyTree");
    const tree = new VocabularyTree<ImageId>({
      branching: readInteger(record, "branching"),
      depth: readInteger(record, "depth"),
      metric: record.metric as "l2" | "hamming",
      seed: readInteger(record, "seed"),
    });
    const words = readInteger(record, "words");
    if (words !== tree._words) {
      throw new TypeError("words does not match branching^depth");
    }
    const trained = record.trained;
    if (typeof trained !== "boolean") {
      throw new TypeError("trained must be a boolean");
    }
    if (trained) {
      const dimensions = readInteger(record, "dimensions");
      if (dimensions < 1) {
        throw new TypeError("dimensions must be positive");
      }
      tree._dimensions = dimensions;
      const wordsPerDescriptor = readInteger(record, "wordsPerDescriptor");
      tree._wordsPerDescriptor = wordsPerDescriptor;
      if (tree._metric === "l2") {
        if (record.binaryLevels !== null) {
          throw new TypeError("unexpected binary levels");
        }
        const rawLevels = readArray(record, "floatLevels");
        if (rawLevels.length !== tree._depth) {
          throw new TypeError("floatLevels has the wrong length");
        }
        const levels: Float64Array[] = [];
        let nodes = 1;
        for (let level = 0; level < tree._depth; level++) {
          const expected =
            nodes * tree._branching * dimensions;
          const raw = rawLevels[level];
          if (!Array.isArray(raw) || raw.length !== expected) {
            throw new TypeError("a float level has the wrong shape");
          }
          const data = new Float64Array(expected);
          for (let position = 0; position < expected; position++) {
            const value = raw[position];
            if (typeof value !== "number" || !Number.isFinite(value)) {
              throw new TypeError("float levels must contain finite numbers");
            }
            data[position] = value;
          }
          levels.push(data);
          nodes *= tree._branching;
        }
        tree._floatLevels = levels;
        tree._binaryLevels = undefined;
      } else {
        if (record.floatLevels !== null) {
          throw new TypeError("unexpected float levels");
        }
        if (wordsPerDescriptor !== Math.ceil(dimensions / 32)) {
          throw new TypeError("wordsPerDescriptor does not match dimensions");
        }
        const rawLevels = readArray(record, "binaryLevels");
        if (rawLevels.length !== tree._depth) {
          throw new TypeError("binaryLevels has the wrong length");
        }
        const levels: Uint32Array[] = [];
        let nodes = 1;
        for (let level = 0; level < tree._depth; level++) {
          const expected =
            nodes * tree._branching * wordsPerDescriptor;
          const raw = rawLevels[level];
          if (!Array.isArray(raw) || raw.length !== expected) {
            throw new TypeError("a binary level has the wrong shape");
          }
          const data = new Uint32Array(expected);
          for (let position = 0; position < expected; position++) {
            const value = raw[position];
            if (
              typeof value !== "number" ||
              !Number.isInteger(value) ||
              value < 0 ||
              value > 0xffff_ffff
            ) {
              throw new TypeError("binary levels must contain uint32 values");
            }
            data[position] = value;
          }
          levels.push(data);
          nodes *= tree._branching;
        }
        tree._binaryLevels = levels;
        tree._floatLevels = undefined;
      }
      tree._trained = true;
      const rawOrder = readArray(record, "order");
      const seen = new Set<ImageId>();
      const countsById = new Map<ImageId, Map<number, number>>();
      for (const id of rawOrder) {
        if (id === undefined) {
          throw new TypeError("order must not contain undefined");
        }
        if (seen.has(id as ImageId)) {
          throw new TypeError("order contains a duplicate id");
        }
        seen.add(id as ImageId);
        tree._order.push(id as ImageId);
        countsById.set(id as ImageId, new Map());
      }
      tree._size = tree._order.length;
      const rawPostings = readArray(record, "postings");
      for (let position = 0; position < rawPostings.length; position++) {
        const pair = rawPostings[position];
        if (!Array.isArray(pair) || pair.length !== 2) {
          throw new TypeError(`postings[${position}] is malformed`);
        }
        const word = pair[0];
        if (
          typeof word !== "number" ||
          !Number.isInteger(word) ||
          word < 0 ||
          word >= tree._words
        ) {
          throw new TypeError("posting word id is invalid");
        }
        if (tree._inverted.has(word)) {
          throw new TypeError("postings contains a duplicate word");
        }
        const rawEntries = pair[1];
        if (!Array.isArray(rawEntries)) {
          throw new TypeError("posting entries must be an array");
        }
        const postings = new HashMap<ImageId, number>();
        for (const entry of rawEntries) {
          if (
            !Array.isArray(entry) ||
            entry.length !== 2 ||
            entry[0] === undefined
          ) {
            throw new TypeError("a posting entry is malformed");
          }
          const id = entry[0] as ImageId;
          const tf = readNumberValue(entry[1], "tf");
          if (!Number.isInteger(tf) || tf < 1) {
            throw new TypeError("tf must be a positive integer");
          }
          if (!seen.has(id)) {
            throw new TypeError("a posting references an unknown image");
          }
          if (postings.has(id)) {
            throw new TypeError("a posting repeats an image");
          }
          postings.set(id, tf);
          (countsById.get(id) as Map<number, number>).set(word, tf);
        }
        tree._inverted.set(word, postings);
      }
      tree._images = new HashMap<ImageId, Map<number, number>>();
      for (const id of tree._order) {
        tree._images.set(id, countsById.get(id) as Map<number, number>);
      }
      tree._norms = new HashMap<ImageId, number>();
      tree._normsDirty = true;
    } else {
      if (
        record.floatLevels !== null ||
        record.binaryLevels !== null ||
        readArray(record, "order").length !== 0 ||
        readArray(record, "postings").length !== 0
      ) {
        throw new TypeError("untrained tree must not store a codebook or images");
      }
      tree._trained = false;
      tree._floatLevels = undefined;
      tree._binaryLevels = undefined;
    }
    if (tree.validate() !== true) {
      throw new TypeError("serialized vocabulary tree is malformed");
    }
    return tree;
  }

  override validate(): true | string {
    if (!Number.isInteger(this._branching) || this._branching < 1) {
      return "branching must be a positive integer";
    }
    if (!Number.isInteger(this._depth) || this._depth < 1) {
      return "depth must be a positive integer";
    }
    if (
      this._metric !== "l2" &&
      this._metric !== "hamming"
    ) {
      return "metric is invalid";
    }
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._order.length !== this._size) {
      return "image order length does not match size";
    }
    if (this._images.size !== this._size) {
      return "image table size does not match size";
    }
    if (this._trained) {
      if (!Number.isInteger(this._dimensions) || this._dimensions < 1) {
        return "dimensions must be a positive integer";
      }
      if (this._metric === "l2") {
        if (
          !Array.isArray(this._floatLevels) ||
          this._floatLevels.length !== this._depth
        ) {
          return "float levels have the wrong shape";
        }
        let nodes = 1;
        for (const level of this._floatLevels) {
          if (
            !(level instanceof Float64Array) ||
            level.length !== nodes * this._branching * this._dimensions
          ) {
            return "a float level has the wrong shape";
          }
          for (let index = 0; index < level.length; index++) {
            if (!Number.isFinite(level[index])) {
              return "a float level contains a non-finite value";
            }
          }
          nodes *= this._branching;
        }
      } else {
        if (this._wordsPerDescriptor !== this._dimensions / 32) {
          return "wordsPerDescriptor is inconsistent with dimensions";
        }
        if (
          !Array.isArray(this._binaryLevels) ||
          this._binaryLevels.length !== this._depth
        ) {
          return "binary levels have the wrong shape";
        }
        let nodes = 1;
        for (const level of this._binaryLevels) {
          if (
            !(level instanceof Uint32Array) ||
            level.length !== nodes * this._branching * this._wordsPerDescriptor
          ) {
            return "a binary level has the wrong shape";
          }
          nodes *= this._branching;
        }
      }
    } else if (
      this._floatLevels !== undefined ||
      this._binaryLevels !== undefined ||
      this._size !== 0
    ) {
      return "untrained tree has codebook or image state";
    }
    const seen = new Set<ImageId>();
    for (const id of this._order) {
      if (seen.has(id)) {
        return "order contains a duplicate id";
      }
      seen.add(id);
      if (!this._images.has(id)) {
        return "an ordered image is missing from the image table";
      }
      const counts = this._images.get(id) as Map<number, number>;
      for (const [word, tf] of counts) {
        if (!Number.isInteger(word) || word < 0 || word >= this._words) {
          return "an image has an invalid word id";
        }
        if (!Number.isInteger(tf) || tf < 1) {
          return "an image has an invalid term frequency";
        }
        const postings = this._inverted.get(word);
        if (postings === undefined || postings.get(id) !== tf) {
          return "inverted postings disagree with image counts";
        }
      }
    }
    for (const [word, postings] of this._inverted) {
      if (!Number.isInteger(word) || word < 0 || word >= this._words) {
        return "inverted table has an invalid word id";
      }
      for (const [id, tf] of postings) {
        if (!seen.has(id)) {
          return "posting references an unknown image";
        }
        const counts = this._images.get(id) as Map<number, number>;
        if (counts.get(word) !== tf) {
          return "posting disagrees with image counts";
        }
      }
    }
    return true;
  }
}

function hammingWord(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}
