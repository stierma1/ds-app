import {
  ContainerBase,
  SeededRandom,
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import { BinaryHeap } from "../../heaps/index.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  Raster,
  VocabularyTree,
} from "../../vision/index.ts";
import type { DescriptorIndex } from "../../vision/index.ts";
import type {
  FeatureOptions,
  ImageMatch,
  ImageSignature,
  MatchOptions,
  MatcherDescriptor,
  QueryOptions,
  QueryResult,
  QueryStats,
  VerifyOptions,
} from "./types.ts";
import {
  FEATURE_OPTION_KEYS,
  cloneSignature,
  extractImageSignature,
  isDescriptorKind,
  isFloatKind,
  mergeFeatureOptions,
  resolveFeatureOptions,
  validateSignature,
} from "./features.ts";
import type { ResolvedFeatureOptions } from "./features.ts";
import {
  assertCompatibleSignatures,
  buildDescriptorIndex,
  compareSignatures,
  compareSignaturesInternal,
  createDescriptorIndex,
  emptyMatchList,
  matchSignaturesWithIndexes,
  resolveMatchOptions,
  resolveVerifyOptions,
  verifyMatches,
} from "./matching.ts";
import type {
  ResolvedMatchOptions,
  ResolvedVerifyOptions,
  SignatureMatchList,
} from "./matching.ts";

void compareSignatures;

function now(): number {
  const performanceValue = (
    globalThis as {
      performance?: { now?: () => number };
    }
  ).performance;
  if (
    performanceValue !== undefined &&
    typeof performanceValue.now === "function"
  ) {
    return performanceValue.now();
  }
  return Date.now();
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function assertOptionsObject(
  value: unknown,
  name = "options",
): Record<string, unknown> {
  if (!isPlainObject(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function assertIntegerValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertNonNegativeInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return integer;
}

function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

function assertId(id: unknown, name = "id"): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

export interface ResolvedVocabularyConfig {
  branching: number;
  depth: number;
  iterations: number;
  sample: number;
}

const DEFAULT_VOCABULARY_CONFIG: ResolvedVocabularyConfig = {
  branching: 10,
  depth: 6,
  iterations: 10,
  sample: 100000,
};

function resolveVocabularyConfig(
  value: unknown,
  defaults: ResolvedVocabularyConfig = DEFAULT_VOCABULARY_CONFIG,
): ResolvedVocabularyConfig {
  if (value === undefined) {
    return { ...defaults };
  }
  const input = assertOptionsObject(value, "vocabulary");
  const branching =
    input.branching === undefined
      ? defaults.branching
      : assertPositiveInteger(input.branching, "vocabulary.branching");
  const depth =
    input.depth === undefined
      ? defaults.depth
      : assertPositiveInteger(input.depth, "vocabulary.depth");
  const iterations =
    input.iterations === undefined
      ? defaults.iterations
      : assertPositiveInteger(input.iterations, "vocabulary.iterations");
  const sample =
    input.sample === undefined
      ? defaults.sample
      : assertPositiveInteger(input.sample, "vocabulary.sample");
  return { branching, depth, iterations, sample };
}

interface ResolvedQueryOptions {
  features: ResolvedFeatureOptions;
  featureOptions: FeatureOptions;
  match: ResolvedMatchOptions;
  verify: ResolvedVerifyOptions;
  topK: number;
  candidates: number;
  retrieval: "auto" | "vocabulary" | "exhaustive";
  minQuality: number;
  vocabulary: ResolvedVocabularyConfig;
}

function resolveQueryOptions(
  input: Record<string, unknown>,
  defaultFeatures: FeatureOptions | undefined,
  seedFallback: number,
  binaryOverride: boolean | undefined,
  defaultVocabulary: ResolvedVocabularyConfig = DEFAULT_VOCABULARY_CONFIG,
): ResolvedQueryOptions {
  const featureOverride: Record<string, unknown> = {};
  for (const key of FEATURE_OPTION_KEYS) {
    if (input[key] !== undefined) {
      featureOverride[key] = input[key];
    }
  }
  if (input.seed !== undefined) {
    featureOverride.seed = input.seed;
  }
  const mergedFeatureOptions = mergeFeatureOptions(
    defaultFeatures,
    featureOverride as FeatureOptions,
  );
  const features = resolveFeatureOptions(mergedFeatureOptions, seedFallback);
  const featureOptions: FeatureOptions = {
    ...mergedFeatureOptions,
    seed: features.seed,
  };
  const binary =
    binaryOverride === undefined
      ? !isFloatKind(features.kind)
      : binaryOverride;
  const seed =
    input.seed === undefined
      ? assertIntegerValue(seedFallback, "seed")
      : assertIntegerValue(input.seed, "seed");
  const matchInput: Record<string, unknown> = {};
  for (const key of [
    "index",
    "ratio",
    "crossCheck",
    "consistent",
    "maxAngleDelta",
    "maxScaleRatio",
    "budget",
  ]) {
    if (input[key] !== undefined) {
      matchInput[key] = input[key];
    }
  }
  matchInput.seed = seed;
  const match = resolveMatchOptions(matchInput, binary);
  const verifyInput: Record<string, unknown> = {};
  for (const key of [
    "method",
    "threshold",
    "confidence",
    "maxIterations",
    "minInliers",
    "minInlierRatio",
    "coverageGrid",
    "houghBins",
  ]) {
    if (input[key] !== undefined) {
      verifyInput[key] = input[key];
    }
  }
  verifyInput.seed = seed;
  const verify = resolveVerifyOptions(verifyInput);
  const topK =
    input.topK === undefined
      ? 10
      : assertNonNegativeInteger(input.topK, "topK");
  const candidates =
    input.candidates === undefined
      ? 64
      : assertNonNegativeInteger(input.candidates, "candidates");
  const retrieval =
    input.retrieval === undefined ? "auto" : input.retrieval;
  if (
    retrieval !== "auto" &&
    retrieval !== "vocabulary" &&
    retrieval !== "exhaustive"
  ) {
    throw new TypeError(
      "retrieval must be 'auto', 'vocabulary', or 'exhaustive'",
    );
  }
  const minQuality =
    input.minQuality === undefined
      ? 0
      : assertFiniteNumber(input.minQuality, "minQuality");
  if (minQuality < 0 || minQuality > 1) {
    throw new RangeError("minQuality must be in [0, 1]");
  }
  const vocabulary = resolveVocabularyConfig(
    input.vocabulary,
    defaultVocabulary,
  );
  return {
    features,
    featureOptions,
    match,
    verify,
    topK,
    candidates,
    retrieval,
    minQuality,
    vocabulary,
  };
}

interface CandidateEntry {
  id: string;
  signature: ImageSignature;
}

interface DescriptorKey {
  metric: "l2" | "hamming";
  dimensions: number;
  key: string;
}

function descriptorKey(descriptors: MatcherDescriptor): DescriptorKey {
  if (descriptors instanceof DescriptorMatrix) {
    return {
      metric: "l2",
      dimensions: descriptors.dimensions,
      key: `l2:${descriptors.dimensions}`,
    };
  }
  return {
    metric: "hamming",
    dimensions: descriptors.bits,
    key: `hamming:${descriptors.bits}`,
  };
}

function descriptorMatchesKey(
  descriptors: MatcherDescriptor,
  key: DescriptorKey,
): boolean {
  if (key.metric === "l2") {
    return (
      descriptors instanceof DescriptorMatrix &&
      descriptors.dimensions === key.dimensions
    );
  }
  return (
    descriptors instanceof BinaryDescriptorSet &&
    descriptors.bits === key.dimensions
  );
}

function vocabularyConfigKey(
  key: DescriptorKey,
  config: ResolvedVocabularyConfig,
  seed: number,
): string {
  return `${key.key}|${config.branching}|${config.depth}|${config.iterations}|${config.sample}|${seed}`;
}

interface SampleLocation {
  entryIndex: number;
  rowIndex: number;
}

function collectSample(
  entries: CandidateEntry[],
  key: DescriptorKey,
  limit: number,
  seed: number,
): DescriptorMatrix | BinaryDescriptorSet | undefined {
  const compatibleIndices: number[] = [];
  let total = 0;
  for (let index = 0; index < entries.length; index++) {
    const entry = entries[index] as CandidateEntry;
    const descriptors = entry.signature.descriptors;
    if (descriptorMatchesKey(descriptors, key) && descriptors.size > 0) {
      compatibleIndices.push(index);
      total += descriptors.size;
    }
  }
  if (total === 0) {
    return undefined;
  }
  const count = Math.min(limit, total);
  const locations: SampleLocation[] = [];
  if (count === total) {
    for (const entryIndex of compatibleIndices) {
      const entry = entries[entryIndex] as CandidateEntry;
      for (let rowIndex = 0; rowIndex < entry.signature.descriptors.size; rowIndex++) {
        locations.push({ entryIndex, rowIndex });
      }
    }
  } else {
    const indices = new Int32Array(total);
    for (let index = 0; index < total; index++) {
      indices[index] = index;
    }
    const rng = new SeededRandom(seed);
    for (let index = 0; index < count; index++) {
      const swap = rng.integer(index, total);
      const temporary = indices[index] as number;
      indices[index] = indices[swap] as number;
      indices[swap] = temporary;
    }
    const chosen = Array.from(indices.subarray(0, count));
    chosen.sort((a, b) => a - b);
    let consumed = 0;
    let pointer = 0;
    for (const entryIndex of compatibleIndices) {
      const entry = entries[entryIndex] as CandidateEntry;
      const size = entry.signature.descriptors.size;
      while (pointer < chosen.length && (chosen[pointer] as number) < consumed) {
        pointer++;
      }
      while (
        pointer < chosen.length &&
        (chosen[pointer] as number) < consumed + size
      ) {
        locations.push({
          entryIndex,
          rowIndex: (chosen[pointer] as number) - consumed,
        });
        pointer++;
      }
      consumed += size;
      if (locations.length === count) {
        break;
      }
    }
  }
  if (key.metric === "l2") {
    const sample = new DescriptorMatrix(key.dimensions, {
      capacity: Math.max(1, locations.length),
    });
    for (const location of locations) {
      const entry = entries[location.entryIndex] as CandidateEntry;
      const descriptors = entry.signature.descriptors as DescriptorMatrix;
      sample.push(descriptors.row(location.rowIndex));
    }
    return sample;
  }
  const sample = new BinaryDescriptorSet(key.dimensions, {
    capacity: Math.max(1, locations.length),
  });
  for (const location of locations) {
    const entry = entries[location.entryIndex] as CandidateEntry;
    const descriptors = entry.signature.descriptors as BinaryDescriptorSet;
    sample.push(descriptors.row(location.rowIndex));
  }
  return sample;
}

function trainVocabularyTree(
  entries: CandidateEntry[],
  key: DescriptorKey,
  config: ResolvedVocabularyConfig,
  seed: number,
): VocabularyTree<string> | undefined {
  const sample = collectSample(entries, key, config.sample, seed);
  if (sample === undefined) {
    return undefined;
  }
  let depth = config.depth;
  const branching = config.branching;
  while (
    depth > 1 &&
    Math.pow(branching, depth - 1) > Math.max(1, sample.size)
  ) {
    depth--;
  }
  const units =
    key.metric === "l2" ? key.dimensions : Math.ceil(key.dimensions / 32);
  const bytesPerValue = key.metric === "l2" ? 8 : 4;
  const maxBytes = 128 * 1024 * 1024;
  while (
    depth > 1 &&
    Math.pow(branching, depth) * units * bytesPerValue > maxBytes
  ) {
    depth--;
  }
  const tree = new VocabularyTree<string>({
    branching,
    depth,
    metric: key.metric,
    seed,
  });
  tree.train(sample, { iterations: config.iterations });
  for (const entry of entries) {
    const descriptors = entry.signature.descriptors;
    if (descriptorMatchesKey(descriptors, key) && descriptors.size > 0) {
      tree.addImage(entry.id, descriptors);
    }
  }
  return tree;
}

function selectCandidates(
  query: ImageSignature,
  pool: CandidateEntry[],
  options: ResolvedQueryOptions,
  getTree: () => VocabularyTree<string> | undefined,
): { indices: number[]; retrieval: "exhaustive" | "vocabulary" } {
  const exhaustive = (): { indices: number[]; retrieval: "exhaustive" } => ({
    indices: Array.from({ length: pool.length }, (_, index) => index),
    retrieval: "exhaustive",
  });
  if (
    options.candidates === 0 ||
    pool.length <= options.candidates ||
    options.retrieval === "exhaustive" ||
    query.descriptors.size === 0
  ) {
    return exhaustive();
  }
  const tree = getTree();
  if (tree === undefined) {
    return exhaustive();
  }
  const requested = Math.min(options.candidates, pool.length);
  let ranked: Array<{ id: string; score: number }>;
  try {
    ranked = tree.query(query.descriptors, requested);
  } catch {
    return exhaustive();
  }
  const indexById = new Map<string, number>();
  for (let index = 0; index < pool.length; index++) {
    const id = (pool[index] as CandidateEntry).id;
    if (!indexById.has(id)) {
      indexById.set(id, index);
    }
  }
  const chosen: number[] = [];
  const used = new Set<number>();
  for (const result of ranked) {
    const index = indexById.get(result.id);
    if (index !== undefined && !used.has(index)) {
      used.add(index);
      chosen.push(index);
      if (chosen.length >= requested) {
        break;
      }
    }
  }
  if (chosen.length < requested) {
    for (let index = 0; index < pool.length && chosen.length < requested; index++) {
      if (!used.has(index)) {
        used.add(index);
        chosen.push(index);
      }
    }
  }
  return { indices: chosen, retrieval: "vocabulary" };
}

function compareIds(left: string, right: string): number {
  if (left < right) return -1;
  if (left > right) return 1;
  return 0;
}

function compareMatches(left: ImageMatch, right: ImageMatch): number {
  if (left.verified !== right.verified) {
    return left.verified ? -1 : 1;
  }
  if (left.score.quality !== right.score.quality) {
    return right.score.quality - left.score.quality;
  }
  if (left.score.inliers !== right.score.inliers) {
    return right.score.inliers - left.score.inliers;
  }
  if (left.score.mutualMatches !== right.score.mutualMatches) {
    return right.score.mutualMatches - left.score.mutualMatches;
  }
  return compareIds(left.id, right.id);
}

function rankMatches(
  matches: ImageMatch[],
  topK: number,
  minQuality: number,
  fullLibrary: boolean,
): ImageMatch[] {
  if (topK === 0) {
    return [];
  }
  const filtered = matches.filter(
    (match) =>
      Number.isFinite(match.score.quality) &&
      match.score.quality >= minQuality,
  );
  const allowed = fullLibrary
    ? filtered
    : filtered.filter((match) => match.verified);
  const limit = Math.min(topK, allowed.length);
  if (limit === 0) {
    return [];
  }
  const worseFirst = (left: ImageMatch, right: ImageMatch): number =>
    compareMatches(right, left);
  const heap = new BinaryHeap<ImageMatch>(worseFirst);
  for (const match of allowed) {
    if (heap.size < limit) {
      heap.push(match);
    } else {
      const worst = heap.peek() as ImageMatch;
      if (compareMatches(match, worst) < 0) {
        heap.pop();
        heap.push(match);
      }
    }
  }
  return heap.toArray().sort(compareMatches);
}

function evaluateAndRank(
  query: ImageSignature,
  pool: CandidateEntry[],
  options: ResolvedQueryOptions,
  selection: { indices: number[]; retrieval: "exhaustive" | "vocabulary" },
  librarySize: number,
  featureMs: number,
  targetIndexFor: (entry: CandidateEntry) => DescriptorIndex<number>,
): QueryResult {
  let matchMs = 0;
  let verifyMs = 0;
  let distanceEvaluations = 0;
  const queryIndex =
    options.match.crossCheck && query.descriptors.size > 0
      ? createDescriptorIndex(query.descriptors, options.match, true)
      : undefined;
  if (queryIndex !== undefined) {
    const buildStart = now();
    buildDescriptorIndex(queryIndex, query.descriptors);
    matchMs += now() - buildStart;
  }
  const matches: ImageMatch[] = [];
  for (const poolIndex of selection.indices) {
    const candidate = pool[poolIndex] as CandidateEntry;
    assertCompatibleSignatures(query, candidate.signature);
    const matchStart = now();
    let matchList: SignatureMatchList;
    if (query.descriptors.size === 0 || candidate.signature.descriptors.size === 0) {
      matchList = emptyMatchList();
    } else {
      const targetIndex = targetIndexFor(candidate);
      matchList = matchSignaturesWithIndexes(
        query,
        candidate.signature,
        queryIndex,
        targetIndex,
        options.match,
      );
    }
    matchMs += now() - matchStart;
    distanceEvaluations += matchList.distanceEvaluations;
    const verifyStart = now();
    const verification = verifyMatches(
      matchList,
      query,
      candidate.signature,
      options.verify,
    );
    verifyMs += now() - verifyStart;
    const imageMatch: ImageMatch = {
      id: candidate.id,
      verified: verification.verified,
      score: verification.score,
    };
    if (verification.transform !== undefined) {
      imageMatch.transform = verification.transform;
    }
    if (verification.model !== undefined) {
      imageMatch.model = verification.model;
    }
    if (verification.inlierPairs !== undefined) {
      imageMatch.inlierPairs = verification.inlierPairs;
    }
    matches.push(imageMatch);
  }
  const rankStart = now();
  const ranked = rankMatches(
    matches,
    options.topK,
    options.minQuality,
    options.topK >= pool.length,
  );
  const rankMs = now() - rankStart;
  const stats: QueryStats = {
    retrieval: selection.retrieval,
    librarySize,
    candidatesEvaluated: selection.indices.length,
    queryKeypoints: query.keypoints.size,
    distanceEvaluations,
    featureMs,
    matchMs,
    verifyMs,
    rankMs,
  };
  return { matches: ranked, stats };
}

export function rankSignatures(
  queryValue: ImageSignature,
  library: Iterable<ImageSignature>,
  options: QueryOptions = {},
): QueryResult {
  const query = validateSignature(queryValue, "query");
  const input = assertOptionsObject(options);
  if (
    library === null ||
    (typeof library !== "object" && typeof library !== "function") ||
    typeof (library as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("library must be an iterable of ImageSignatures");
  }
  const signatures: ImageSignature[] = [];
  for (const item of library) {
    signatures.push(validateSignature(item, "library signature"));
  }
  const binary = !(query.descriptors instanceof DescriptorMatrix);
  const resolved = resolveQueryOptions(input, undefined, 0, binary);
  const pool: CandidateEntry[] = signatures.map((signature) => ({
    id: signature.id,
    signature,
  }));
  let temporaryTree: VocabularyTree<string> | undefined;
  let temporaryTreeComputed = false;
  const getTree = (): VocabularyTree<string> | undefined => {
    if (!temporaryTreeComputed) {
      temporaryTreeComputed = true;
      temporaryTree = trainVocabularyTree(
        pool,
        descriptorKey(query.descriptors),
        resolved.vocabulary,
        resolved.match.seed,
      );
    }
    return temporaryTree;
  };
  const selection = selectCandidates(query, pool, resolved, getTree);
  return evaluateAndRank(
    query,
    pool,
    resolved,
    selection,
    signatures.length,
    0,
    (entry) => {
      const index = createDescriptorIndex(
        entry.signature.descriptors,
        resolved.match,
      );
      buildDescriptorIndex(index, entry.signature.descriptors);
      return index;
    },
  );
}

interface ImageMatcherOptions {
  features?: FeatureOptions;
  vocabulary?: QueryOptions["vocabulary"];
  seed?: number;
}

interface IndexCache {
  kind: MatchOptions["index"];
  seed: number;
  index: DescriptorIndex<number>;
}

interface MatcherEntry {
  id: string;
  signature: ImageSignature;
  featureOptions: FeatureOptions | undefined;
  indexCache: IndexCache | undefined;
}

function sanitizeOptions(value: unknown): unknown {
  if (
    value === undefined ||
    value === null ||
    typeof value === "number" ||
    typeof value === "boolean" ||
    typeof value === "string"
  ) {
    return value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeOptions(item));
  }
  if (typeof value === "object") {
    const prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null) {
      return undefined;
    }
    const object = value as Record<string, unknown>;
    const result: Record<string, unknown> = {};
    for (const key of Object.keys(object)) {
      const sanitized = sanitizeOptions(object[key]);
      if (sanitized !== undefined) {
        result[key] = sanitized;
      }
    }
    return result;
  }
  return undefined;
}

function cloneFeatureOptions(options: FeatureOptions | undefined): FeatureOptions | undefined {
  if (options === undefined) {
    return undefined;
  }
  return mergeFeatureOptions(undefined, options);
}

export class ImageMatcher extends ContainerBase<ImageSignature> {
  private readonly _entries = new HashMap<string, MatcherEntry>();
  private _order: string[] = [];
  private readonly _features: FeatureOptions;
  private readonly _vocabularyDefaults: ResolvedVocabularyConfig;
  private readonly _seed: number;
  private _vocabTree: VocabularyTree<string> | undefined;
  private _vocabKey: string | undefined;
  private _vocabConfigKey: string | undefined;
  private _vocabConfig: ResolvedVocabularyConfig | undefined;
  private _vocabSeed: number;
  private _vocabMembers = new Set<string>();
  private _vocabChangedIds = new Set<string>();

  constructor(options: ImageMatcherOptions = {}) {
    super();
    const input = assertOptionsObject(options);
    const seed =
      input.seed === undefined ? 0 : assertIntegerValue(input.seed, "seed");
    this._seed = seed;
    if (input.features !== undefined) {
      resolveFeatureOptions(input.features, seed);
    }
    this._features =
      input.features === undefined
        ? {}
        : (cloneFeatureOptions(
            input.features as FeatureOptions,
          ) as FeatureOptions);
    this._vocabularyDefaults = resolveVocabularyConfig(input.vocabulary);
    this._vocabSeed = seed;
  }

  private _record(id: string): MatcherEntry {
    assertId(id);
    const entry = this._entries.get(id);
    if (entry === undefined) {
      throw new RangeError(`unknown image ${id}`);
    }
    return entry;
  }

  private _allEntries(): CandidateEntry[] {
    const result: CandidateEntry[] = [];
    for (const id of this._order) {
      const entry = this._entries.get(id);
      if (entry !== undefined) {
        result.push({ id, signature: entry.signature });
      }
    }
    return result;
  }

  private _poolEntries(excludeId?: string): CandidateEntry[] {
    const result: CandidateEntry[] = [];
    for (const id of this._order) {
      if (id === excludeId) {
        continue;
      }
      const entry = this._entries.get(id);
      if (entry !== undefined) {
        result.push({ id, signature: entry.signature });
      }
    }
    return result;
  }

  private _insertEntry(
    id: string,
    signature: ImageSignature,
    featureOptions: FeatureOptions | undefined,
  ): void {
    const existing = this._entries.get(id);
    if (existing !== undefined) {
      existing.signature = signature;
      existing.featureOptions = featureOptions;
      existing.indexCache = undefined;
    } else {
      this._entries.set(id, {
        id,
        signature,
        featureOptions,
        indexCache: undefined,
      });
      this._order.push(id);
    }
    this._vocabChangedIds.add(id);
    this._size = this._entries.size;
    this.touch();
  }

  private _targetIndexFor(
    entry: CandidateEntry,
    matchOptions: ResolvedMatchOptions,
  ): DescriptorIndex<number> {
    const cached = this._entries.get(entry.id);
    const keyKind = matchOptions.index;
    if (
      cached !== undefined &&
      cached.indexCache !== undefined &&
      cached.indexCache.kind === keyKind &&
      cached.indexCache.seed === matchOptions.seed
    ) {
      return cached.indexCache.index;
    }
    const index = createDescriptorIndex(entry.signature.descriptors, matchOptions);
    buildDescriptorIndex(index, entry.signature.descriptors);
    if (cached !== undefined) {
      cached.indexCache = {
        kind: keyKind,
        seed: matchOptions.seed,
        index,
      };
      this.touch();
    }
    return index;
  }

  private _applyVocabChanges(key: string): void {
    const tree = this._vocabTree;
    if (tree === undefined || this._vocabChangedIds.size === 0) {
      return;
    }
    const keyInfo: DescriptorKey = key.startsWith("hamming:")
      ? {
          metric: "hamming",
          dimensions: Number(key.slice("hamming:".length)),
          key,
        }
      : {
          metric: "l2",
          dimensions: Number(key.slice("l2:".length)),
          key,
        };
    const changed = Array.from(this._vocabChangedIds).sort(compareIds);
    for (const id of changed) {
      const entry = this._entries.get(id);
      if (
        entry !== undefined &&
        descriptorMatchesKey(entry.signature.descriptors, keyInfo) &&
        entry.signature.descriptors.size > 0
      ) {
        tree.addImage(id, entry.signature.descriptors);
        this._vocabMembers.add(id);
      } else if (this._vocabMembers.has(id)) {
        tree.removeImage(id);
        this._vocabMembers.delete(id);
      }
    }
    this._vocabChangedIds.clear();
  }

  private _syncVocabulary(
    query: ImageSignature,
    config: ResolvedVocabularyConfig,
  ): VocabularyTree<string> | undefined {
    const keyInfo = descriptorKey(query.descriptors);
    const configKey = vocabularyConfigKey(keyInfo, config, this._vocabSeed);
    if (
      this._vocabTree === undefined ||
      this._vocabKey !== keyInfo.key ||
      this._vocabConfigKey !== configKey
    ) {
      const allEntries = this._allEntries();
      const tree = trainVocabularyTree(
        allEntries,
        keyInfo,
        config,
        this._vocabSeed,
      );
      if (tree === undefined) {
        this._vocabTree = undefined;
        this._vocabKey = undefined;
        this._vocabConfigKey = undefined;
        this._vocabConfig = undefined;
        this._vocabMembers = new Set<string>();
        this._vocabChangedIds.clear();
        return undefined;
      }
      this._vocabTree = tree;
      this._vocabKey = keyInfo.key;
      this._vocabConfigKey = configKey;
      this._vocabConfig = { ...config };
      this._vocabMembers = new Set(tree.toArray());
      this._vocabChangedIds.clear();
      return tree;
    }
    this._applyVocabChanges(keyInfo.key);
    return this._vocabTree;
  }

  addImage(
    id: string,
    image: Raster,
    options?: FeatureOptions,
  ): this {
    assertId(id);
    if (!(image instanceof Raster)) {
      throw new TypeError("image must be a Raster");
    }
    if (options !== undefined) {
      assertOptionsObject(options);
    }
    const merged = mergeFeatureOptions(this._features, options);
    const resolved = resolveFeatureOptions(merged, this._seed);
    const signature = extractImageSignature(image, {
      ...merged,
      seed: resolved.seed,
      id,
    });
    this._insertEntry(id, signature, cloneFeatureOptions(merged));
    return this;
  }

  addSignature(signature: unknown): this {
    const valid = validateSignature(signature);
    assertId(valid.id);
    const copied = cloneSignature(valid);
    this._insertEntry(valid.id, copied, undefined);
    return this;
  }

  removeImage(id: string): boolean {
    assertId(id);
    const removed = this._entries.delete(id);
    if (!removed) {
      return false;
    }
    const position = this._order.indexOf(id);
    if (position >= 0) {
      this._order.splice(position, 1);
    }
    this._vocabChangedIds.add(id);
    this._size = this._entries.size;
    this.touch();
    return true;
  }

  hasImage(id: string): boolean {
    assertId(id);
    return this._entries.has(id);
  }

  signature(id: string): ImageSignature | undefined {
    assertId(id);
    return this._entries.get(id)?.signature;
  }

  match(image: Raster, options: QueryOptions = {}): QueryResult {
    if (!(image instanceof Raster)) {
      throw new TypeError("image must be a Raster");
    }
    const input = assertOptionsObject(options);
    const resolved = resolveQueryOptions(
      input,
      this._features,
      this._seed,
      undefined,
      this._vocabularyDefaults,
    );
    const featureStart = now();
    const query = extractImageSignature(image, {
      ...resolved.featureOptions,
      id: "query",
    });
    const featureMs = now() - featureStart;
    const pool = this._poolEntries();
    const selection = selectCandidates(query, pool, resolved, () =>
      this._syncVocabulary(query, resolved.vocabulary),
    );
    return evaluateAndRank(
      query,
      pool,
      resolved,
      selection,
      this.size,
      featureMs,
      (entry) => this._targetIndexFor(entry, resolved.match),
    );
  }

  matchById(id: string, options: QueryOptions = {}): QueryResult {
    const queryEntry = this._record(id);
    const input = assertOptionsObject(options);
    const binary = !(queryEntry.signature.descriptors instanceof DescriptorMatrix);
    const resolved = resolveQueryOptions(
      input,
      this._features,
      this._seed,
      binary,
      this._vocabularyDefaults,
    );
    const query = queryEntry.signature;
    const pool = this._poolEntries(id);
    const selection = selectCandidates(query, pool, resolved, () =>
      this._syncVocabulary(query, resolved.vocabulary),
    );
    return evaluateAndRank(
      query,
      pool,
      resolved,
      selection,
      this.size,
      0,
      (entry) => this._targetIndexFor(entry, resolved.match),
    );
  }

  compare(
    a: string,
    b: string,
    options: MatchOptions & VerifyOptions = {},
  ): ImageMatch {
    const queryEntry = this._record(a);
    const targetEntry = this._record(b);
    const input = assertOptionsObject(options);
    assertCompatibleSignatures(queryEntry.signature, targetEntry.signature);
    const binary =
      !(queryEntry.signature.descriptors instanceof DescriptorMatrix);
    const matchOptions = resolveMatchOptions(input, binary);
    const verifyOptions = resolveVerifyOptions(input);
    const queryIndex =
      matchOptions.crossCheck && queryEntry.signature.descriptors.size > 0
        ? createDescriptorIndex(
            queryEntry.signature.descriptors,
            matchOptions,
            true,
          )
        : undefined;
    if (queryIndex !== undefined) {
      buildDescriptorIndex(queryIndex, queryEntry.signature.descriptors);
    }
    let matches: SignatureMatchList;
    if (
      queryEntry.signature.descriptors.size === 0 ||
      targetEntry.signature.descriptors.size === 0
    ) {
      matches = emptyMatchList();
    } else {
      const targetIndex = this._targetIndexFor(
        { id: b, signature: targetEntry.signature },
        matchOptions,
      );
      matches = matchSignaturesWithIndexes(
        queryEntry.signature,
        targetEntry.signature,
        queryIndex,
        targetIndex,
        matchOptions,
      );
    }
    const verification = verifyMatches(
      matches,
      queryEntry.signature,
      targetEntry.signature,
      verifyOptions,
    );
    const result: ImageMatch = {
      id: targetEntry.id,
      verified: verification.verified,
      score: verification.score,
    };
    if (verification.transform !== undefined) {
      result.transform = verification.transform;
    }
    if (verification.model !== undefined) {
      result.model = verification.model;
    }
    if (verification.inlierPairs !== undefined) {
      result.inlierPairs = verification.inlierPairs;
    }
    return result;
  }

  rebuildVocabulary(options: { seed?: number } = {}): void {
    const input = assertOptionsObject(options);
    if (input.seed !== undefined) {
      this._vocabSeed = assertIntegerValue(input.seed, "seed");
    }
    const entries = this._allEntries();
    let keyInfo: DescriptorKey | undefined;
    for (const entry of entries) {
      if (entry.signature.descriptors.size > 0) {
        keyInfo = descriptorKey(entry.signature.descriptors);
        break;
      }
    }
    if (keyInfo === undefined) {
      this._vocabTree = undefined;
      this._vocabKey = undefined;
      this._vocabConfigKey = undefined;
      this._vocabConfig = undefined;
      this._vocabMembers = new Set<string>();
      this._vocabChangedIds.clear();
      this.touch();
      return;
    }
    const config = { ...this._vocabularyDefaults };
    const tree = trainVocabularyTree(entries, keyInfo, config, this._vocabSeed);
    if (tree === undefined) {
      this._vocabTree = undefined;
      this._vocabKey = undefined;
      this._vocabConfigKey = undefined;
      this._vocabConfig = undefined;
      this._vocabMembers = new Set<string>();
      this._vocabChangedIds.clear();
      this.touch();
      return;
    }
    this._vocabTree = tree;
    this._vocabKey = keyInfo.key;
    this._vocabConfig = config;
    this._vocabConfigKey = vocabularyConfigKey(
      keyInfo,
      config,
      this._vocabSeed,
    );
    this._vocabMembers = new Set(tree.toArray());
    this._vocabChangedIds.clear();
    this.touch();
  }

  override clear(): void {
    this._entries.clear();
    this._order = [];
    this._vocabTree = undefined;
    this._vocabKey = undefined;
    this._vocabConfigKey = undefined;
    this._vocabConfig = undefined;
    this._vocabMembers = new Set<string>();
    this._vocabChangedIds = new Set<string>();
    this._size = 0;
    this.touch();
  }

  override toArray(): ImageSignature[] {
    return this._order
      .map((id) => this._entries.get(id)?.signature)
      .filter((signature): signature is ImageSignature => signature !== undefined)
      .sort((left, right) => compareIds(left.id, right.id));
  }

  override [Symbol.iterator](): IterableIterator<ImageSignature> {
    return this.snapshotIterator(this.toArray());
  }

  override validate(): true | string {
    const entriesStatus = this._entries.validate();
    if (entriesStatus !== true) {
      return `entries: ${entriesStatus}`;
    }
    if (this._size !== this._entries.size) {
      return "size does not match the entry table";
    }
    if (this._order.length !== this._entries.size) {
      return "order length does not match the entry count";
    }
    const seen = new Set<string>();
    for (const id of this._order) {
      if (seen.has(id)) {
        return "order contains a duplicate id";
      }
      seen.add(id);
      const entry = this._entries.get(id);
      if (entry === undefined) {
        return `order references a missing image ${id}`;
      }
      if (entry.id !== id) {
        return `entry key ${id} does not match its id`;
      }
      let signature: ImageSignature;
      try {
        signature = validateSignature(entry.signature, `image ${id}`);
      } catch (error) {
        return `image ${id}: ${(error as Error).message}`;
      }
      if (signature.id !== id) {
        return `image ${id} signature id does not match its key`;
      }
      if (entry.indexCache !== undefined) {
        const cache = entry.indexCache;
        const indexStatus = cache.index.validate();
        if (indexStatus !== true) {
          return `image ${id} cached index: ${indexStatus}`;
        }
        const descriptors = signature.descriptors;
        if (descriptors instanceof DescriptorMatrix) {
          if (
            cache.kind === "mih" ||
            cache.kind === undefined ||
            cache.index.metric !== "l2" ||
            cache.index.dimensions !== descriptors.dimensions
          ) {
            return `image ${id} cached index does not match its float descriptors`;
          }
        } else if (
          (cache.kind !== "mih" && cache.kind !== "linear") ||
          cache.index.metric !== "hamming" ||
          cache.index.dimensions !== descriptors.bits
        ) {
          return `image ${id} cached index does not match its binary descriptors`;
        }
        if (!Number.isInteger(cache.seed)) {
          return `image ${id} cached index has an invalid seed`;
        }
        if (cache.index.size !== descriptors.size) {
          return `image ${id} cached index has the wrong entry count`;
        }
      }
    }
    for (const id of this._entries.keys()) {
      if (!seen.has(id)) {
        return `entry ${id} is missing from the order`;
      }
    }
    if (this._vocabTree !== undefined) {
      const treeStatus = this._vocabTree.validate();
      if (treeStatus !== true) {
        return `vocabulary: ${treeStatus}`;
      }
      if (
        this._vocabKey === undefined ||
        this._vocabTree.dimensions <= 0 ||
        (this._vocabTree.metric === "l2" &&
          this._vocabKey !== `l2:${this._vocabTree.dimensions}`) ||
        (this._vocabTree.metric === "hamming" &&
          this._vocabKey !== `hamming:${this._vocabTree.dimensions}`)
      ) {
        return "vocabulary tree does not match its key";
      }
      const treeIds = this._vocabTree.toArray();
      const treeIdSet = new Set<string>();
      for (const id of treeIds) {
        if (treeIdSet.has(id)) {
          return "vocabulary order contains a duplicate id";
        }
        treeIdSet.add(id);
      }
      for (const id of this._vocabMembers) {
        if (!treeIdSet.has(id)) {
          return `vocabulary member ${id} is missing from the tree`;
        }
      }
      for (const id of treeIdSet) {
        if (!this._vocabMembers.has(id)) {
          return `vocabulary tree image ${id} is missing from the members`;
        }
      }
      if (this._vocabChangedIds.size === 0) {
        for (const id of treeIdSet) {
          if (!this._entries.has(id)) {
            return `vocabulary references a missing image ${id}`;
          }
        }
        const keyInfo: DescriptorKey = this._vocabKey.startsWith("hamming:")
          ? {
              metric: "hamming",
              dimensions: Number(
                this._vocabKey.slice("hamming:".length),
              ),
              key: this._vocabKey,
            }
          : {
              metric: "l2",
              dimensions: Number(this._vocabKey.slice("l2:".length)),
              key: this._vocabKey,
            };
        for (const entry of this._entries.values()) {
          const shouldBeMember =
            entry.signature.descriptors.size > 0 &&
            descriptorMatchesKey(entry.signature.descriptors, keyInfo);
          if (shouldBeMember !== this._vocabMembers.has(entry.id)) {
            return `vocabulary membership disagrees with image ${entry.id}`;
          }
        }
      }
    } else if (
      this._vocabKey !== undefined ||
      this._vocabMembers.size > 0
    ) {
      return "vocabulary state exists without a tree";
    }
    return true;
  }

  override serialize(): string {
    if (this._vocabTree !== undefined && this._vocabKey !== undefined) {
      this._applyVocabChanges(this._vocabKey);
    }
    const entries = this._order.map((id) => {
      const entry = this._entries.get(id) as MatcherEntry;
      const signature = entry.signature;
      const descriptors = signature.descriptors;
      return {
        id: signature.id,
        width: signature.width,
        height: signature.height,
        kind: signature.kind,
        keypoints: JSON.parse(signature.keypoints.serialize()) as unknown,
        descriptors: JSON.parse(descriptors.serialize()) as unknown,
      };
    });
    const sanitizedFeatures = sanitizeOptions(this._features) as
      | Record<string, unknown>
      | undefined;
    if (
      sanitizedFeatures !== undefined &&
      isPlainObject(sanitizedFeatures.describe)
    ) {
      delete sanitizedFeatures.describe.pyramid;
    }
    const record: Record<string, unknown> = {
      features: sanitizedFeatures,
      vocabulary: { ...this._vocabularyDefaults },
      seed: this._seed,
      order: this._order.slice(),
      entries,
      vocabularySeed: this._vocabSeed,
      vocabularyTree:
        this._vocabTree === undefined
          ? null
          : (JSON.parse(this._vocabTree.serialize()) as unknown),
      vocabularyKey: this._vocabKey ?? null,
      vocabularyConfig:
        this._vocabConfig === undefined ? null : { ...this._vocabConfig },
    };
    return serializeRecord("ImageMatcher", record);
  }

  static deserialize(json: unknown): ImageMatcher {
    const record = parseSerialized(json, "ImageMatcher");
    const featuresRaw: unknown =
      record.features === undefined || record.features === null
        ? {}
        : record.features;
    const vocabularyRaw =
      record.vocabulary === undefined ? undefined : record.vocabulary;
    const seed =
      record.seed === undefined
        ? 0
        : assertIntegerValue(record.seed, "seed");
    const matcher = new ImageMatcher({
      features: featuresRaw as FeatureOptions,
      vocabulary: vocabularyRaw as QueryOptions["vocabulary"],
      seed,
    });
    const rawEntries = readArray(record, "entries");
    const rawOrder = readArray(record, "order");
    const parsedEntries = new Map<string, MatcherEntry>();
    for (let index = 0; index < rawEntries.length; index++) {
      const raw = readObject(rawEntries[index], `entries[${index}]`);
      const id = readString(raw, "id");
      assertId(id, `entries[${index}].id`);
      if (parsedEntries.has(id)) {
        throw new TypeError(`entries[${index}] duplicates id ${id}`);
      }
      const kind = readString(raw, "kind");
      if (!isDescriptorKind(kind)) {
        throw new TypeError(`entries[${index}].kind is invalid`);
      }
      const width = readNumberValue(raw.width, `entries[${index}].width`);
      const height = readNumberValue(raw.height, `entries[${index}].height`);
      const keypointsRaw = readObject(
        raw.keypoints,
        `entries[${index}].keypoints`,
      );
      const descriptorsRaw = readObject(
        raw.descriptors,
        `entries[${index}].descriptors`,
      );
      const keypoints = KeypointSet.deserialize(keypointsRaw);
      const descriptors = isFloatKind(kind)
        ? DescriptorMatrix.deserialize(descriptorsRaw)
        : BinaryDescriptorSet.deserialize(descriptorsRaw);
      const signature = validateSignature(
        {
          id,
          width,
          height,
          kind,
          keypoints,
          descriptors,
        },
        `entries[${index}]`,
      );
      parsedEntries.set(id, {
        id,
        signature,
        featureOptions: undefined,
        indexCache: undefined,
      });
    }
    if (rawOrder.length !== rawEntries.length) {
      throw new TypeError("order length does not match entries");
    }
    const order: string[] = [];
    const orderSeen = new Set<string>();
    for (let index = 0; index < rawOrder.length; index++) {
      const id = rawOrder[index];
      if (typeof id !== "string") {
        throw new TypeError(`order[${index}] must be a string`);
      }
      if (orderSeen.has(id)) {
        throw new TypeError(`order[${index}] duplicates id ${id}`);
      }
      if (!parsedEntries.has(id)) {
        throw new TypeError(`order[${index}] references a missing entry`);
      }
      orderSeen.add(id);
      order.push(id);
    }
    for (const id of parsedEntries.keys()) {
      if (!orderSeen.has(id)) {
        throw new TypeError(`entry ${id} is missing from order`);
      }
    }
    for (const id of order) {
      matcher._entries.set(id, parsedEntries.get(id) as MatcherEntry);
    }
    matcher._order = order;
    matcher._size = order.length;
    matcher._vocabChangedIds = new Set<string>();
    if (record.vocabularyTree !== undefined && record.vocabularyTree !== null) {
      const treeRecord = readObject(record.vocabularyTree, "vocabularyTree");
      const tree = VocabularyTree.deserialize<string>(treeRecord);
      if (tree.validate() !== true || tree.dimensions <= 0) {
        throw new TypeError("serialized vocabulary tree is untrained or malformed");
      }
      const treeKey =
        tree.metric === "l2"
          ? `l2:${tree.dimensions}`
          : `hamming:${tree.dimensions}`;
      if (
        record.vocabularyKey !== undefined &&
        record.vocabularyKey !== null &&
        record.vocabularyKey !== treeKey
      ) {
        throw new TypeError("vocabularyKey does not match the vocabulary tree");
      }
      const config = resolveVocabularyConfig(
        record.vocabularyConfig === undefined ||
          record.vocabularyConfig === null
          ? undefined
          : record.vocabularyConfig,
        matcher._vocabularyDefaults,
      );
      const vocabSeed =
        record.vocabularySeed === undefined
          ? matcher._seed
          : assertIntegerValue(record.vocabularySeed, "vocabularySeed");
      const members = new Set(tree.toArray());
      for (const id of members) {
        if (!parsedEntries.has(id)) {
          throw new TypeError(
            "vocabulary tree references a missing image",
          );
        }
      }
      matcher._vocabTree = tree;
      matcher._vocabKey = treeKey;
      matcher._vocabConfig = config;
      matcher._vocabConfigKey = vocabularyConfigKey(
        {
          metric: tree.metric,
          dimensions: tree.dimensions,
          key: treeKey,
        },
        config,
        vocabSeed,
      );
      matcher._vocabSeed = vocabSeed;
      matcher._vocabMembers = members;
      matcher._vocabChangedIds = new Set<string>();
    } else {
      matcher._vocabTree = undefined;
      matcher._vocabKey = undefined;
      matcher._vocabConfig = undefined;
      matcher._vocabConfigKey = undefined;
      matcher._vocabMembers = new Set<string>();
      matcher._vocabChangedIds = new Set<string>();
    }
    const status = matcher.validate();
    if (status !== true) {
      throw new TypeError(status);
    }
    return matcher;
  }
}

export {
  compareSignatures,
  compareSignaturesInternal,
  extractImageSignature,
  rankSignatures as rankImageSignatures,
};
