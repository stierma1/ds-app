import { SeededRandom } from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import { BitSet } from "../../sets/index.ts";
import {
  DenseMatrix,
  QRFactorization,
  SVDFactorization,
} from "../../numeric/index.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  HNSWIndex,
  IVFPQIndex,
  LinearDescriptorIndex,
  MultiIndexHash,
  RandomizedKdForest,
  HoughAccumulator,
} from "../../vision/index.ts";
import type {
  DescriptorIndex,
  DescriptorMatch,
} from "../../vision/index.ts";
import type {
  ImageMatch,
  ImageSignature,
  MatchOptions,
  MatchScore,
  MatcherDescriptor,
  VerifyOptions,
} from "./types.ts";
import {
  assertNonNegativeInteger,
  isFloatKind,
  validateSignature,
} from "./features.ts";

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

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertInteger(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

export interface ResolvedMatchOptions {
  index: "hnsw" | "kd-forest" | "ivfpq" | "linear" | "mih";
  ratio: number;
  crossCheck: boolean;
  consistent: boolean;
  maxAngleDelta: number;
  maxScaleRatio: number;
  budget: number | undefined;
  seed: number;
}

export interface ResolvedVerifyOptions {
  method: "homography" | "similarity" | "hough" | "none";
  threshold: number;
  confidence: number;
  maxIterations: number;
  minInliers: number;
  minInlierRatio: number;
  coverageGrid: number;
  houghBins: [number, number, number, number];
  seed: number;
}

export function resolveMatchOptions(
  value: unknown,
  binary: boolean,
): ResolvedMatchOptions {
  const input = assertOptionsObject(value === undefined ? {} : value);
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
    throw new TypeError(
      "binary descriptors require the 'mih' or 'linear' index",
    );
  }
  if (!binary && index === "mih") {
    throw new TypeError("the 'mih' index requires binary descriptors");
  }
  const ratio =
    input.ratio === undefined
      ? 0.8
      : assertFiniteNumber(input.ratio, "ratio");
  if (!(ratio > 0) || ratio > 1) {
    throw new RangeError("ratio must be in (0, 1]");
  }
  const crossCheck =
    input.crossCheck === undefined
      ? true
      : assertBoolean(input.crossCheck, "crossCheck");
  const consistent =
    input.consistent === undefined
      ? false
      : assertBoolean(input.consistent, "consistent");
  const maxAngleDelta =
    input.maxAngleDelta === undefined
      ? Math.PI / 6
      : assertFiniteNumber(input.maxAngleDelta, "maxAngleDelta");
  if (maxAngleDelta < 0) {
    throw new RangeError("maxAngleDelta must be non-negative");
  }
  const maxScaleRatio =
    input.maxScaleRatio === undefined
      ? 2
      : assertFiniteNumber(input.maxScaleRatio, "maxScaleRatio");
  if (!(maxScaleRatio > 0)) {
    throw new RangeError("maxScaleRatio must be positive");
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
  return {
    index,
    ratio,
    crossCheck,
    consistent,
    maxAngleDelta,
    maxScaleRatio,
    budget,
    seed,
  };
}

export function resolveVerifyOptions(value: unknown): ResolvedVerifyOptions {
  const input = assertOptionsObject(value === undefined ? {} : value);
  const method = input.method === undefined ? "homography" : input.method;
  if (
    method !== "homography" &&
    method !== "similarity" &&
    method !== "hough" &&
    method !== "none"
  ) {
    throw new TypeError(
      "method must be 'homography', 'similarity', 'hough', or 'none'",
    );
  }
  const defaultThreshold = method === "homography" ? 3 : 2;
  const threshold =
    input.threshold === undefined
      ? defaultThreshold
      : assertFiniteNumber(input.threshold, "threshold");
  if (!(threshold > 0)) {
    throw new RangeError("threshold must be positive");
  }
  const confidence =
    input.confidence === undefined
      ? 0.999
      : assertFiniteNumber(input.confidence, "confidence");
  if (!(confidence > 0) || !(confidence < 1)) {
    throw new RangeError("confidence must be in (0, 1)");
  }
  const maxIterations =
    input.maxIterations === undefined
      ? 4000
      : assertPositiveInteger(input.maxIterations, "maxIterations");
  const minInliers =
    input.minInliers === undefined
      ? 8
      : assertNonNegativeInteger(input.minInliers, "minInliers");
  const minInlierRatio =
    input.minInlierRatio === undefined
      ? 0.1
      : assertFiniteNumber(input.minInlierRatio, "minInlierRatio");
  if (minInlierRatio < 0 || minInlierRatio > 1) {
    throw new RangeError("minInlierRatio must be in [0, 1]");
  }
  const coverageGrid =
    input.coverageGrid === undefined
      ? 8
      : assertPositiveInteger(input.coverageGrid, "coverageGrid");
  let houghBins: [number, number, number, number] = [64, 64, 32, 36];
  if (input.houghBins !== undefined) {
    if (!Array.isArray(input.houghBins) || input.houghBins.length !== 4) {
      throw new TypeError("houghBins must be an array of four integers");
    }
    const bins = input.houghBins.map((entry, index) => {
      const value = assertInteger(entry, `houghBins[${index}]`);
      if (value < 1) {
        throw new RangeError(`houghBins[${index}] must be positive`);
      }
      return value;
    }) as [number, number, number, number];
    let product = 1;
    for (const value of bins) {
      product *= value;
      if (product > 2 ** 26) {
        throw new RangeError("houghBins product must not exceed 2^26");
      }
    }
    houghBins = bins;
  }
  const seed =
    input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
  return {
    method,
    threshold,
    confidence,
    maxIterations,
    minInliers,
    minInlierRatio,
    coverageGrid,
    houghBins,
    seed,
  };
}

function descriptorIsBinary(descriptors: MatcherDescriptor): boolean {
  return descriptors instanceof BinaryDescriptorSet;
}

export function createDescriptorIndex(
  descriptors: MatcherDescriptor,
  options: ResolvedMatchOptions,
  reverse = false,
): DescriptorIndex<number> {
  const seed = reverse ? (options.seed + 1) >>> 0 : options.seed;
  if (descriptors instanceof BinaryDescriptorSet) {
    if (options.index === "linear") {
      return new LinearDescriptorIndex<number>({
        dimensions: descriptors.bits,
        metric: "hamming",
      });
    }
    return new MultiIndexHash<number>({ bits: descriptors.bits });
  }
  if (options.index === "linear") {
    return new LinearDescriptorIndex<number>({
      dimensions: descriptors.dimensions,
      metric: "l2",
    });
  }
  if (options.index === "kd-forest") {
    return new RandomizedKdForest<number>({
      dimensions: descriptors.dimensions,
      metric: "l2",
      seed,
    });
  }
  if (options.index === "ivfpq") {
    const count = descriptors.size;
    const nlist = Math.max(
      1,
      Math.min(64, Math.floor(Math.sqrt(Math.max(1, count)))),
    );
    let subquantizers = 8;
    while (subquantizers > 1 && descriptors.dimensions % subquantizers !== 0) {
      subquantizers--;
    }
    return new IVFPQIndex<number>({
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
  return new HNSWIndex<number>({
    dimensions: descriptors.dimensions,
    metric: "l2",
    seed,
    efSearch: Math.min(256, Math.max(64, descriptors.size)),
  });
}

export function buildDescriptorIndex(
  index: DescriptorIndex<number>,
  descriptors: MatcherDescriptor,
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

export interface SignatureMatchList {
  readonly size: number;
  readonly queryIndex: Int32Array;
  readonly targetIndex: Int32Array;
  readonly distance: Float32Array;
  readonly ratio: Float32Array;
  readonly ratioMatches: number;
  readonly mutualMatches: number;
  readonly distanceEvaluations: number;
}

export function emptyMatchList(
  ratioMatches = 0,
  mutualMatches = 0,
  distanceEvaluations = 0,
): SignatureMatchList {
  return {
    size: 0,
    queryIndex: new Int32Array(0),
    targetIndex: new Int32Array(0),
    distance: new Float32Array(0),
    ratio: new Float32Array(0),
    ratioMatches,
    mutualMatches,
    distanceEvaluations,
  };
}

function wrapAngle(angle: number): number {
  const twoPi = 2 * Math.PI;
  let value = angle % twoPi;
  if (value >= Math.PI) value -= twoPi;
  if (value < -Math.PI) value += twoPi;
  if (value >= Math.PI) value -= twoPi;
  return value === 0 ? 0 : value;
}

interface MatchCandidate {
  queryIndex: number;
  trainIndex: number;
  distance: number;
  ratio: number;
}

export function assertCompatibleSignatures(
  query: ImageSignature,
  target: ImageSignature,
): void {
  const queryFloat = isFloatKind(query.kind);
  const targetFloat = isFloatKind(target.kind);
  if (queryFloat !== targetFloat) {
    throw new TypeError("descriptor kinds must match");
  }
  if (queryFloat) {
    const q = query.descriptors as DescriptorMatrix;
    const t = target.descriptors as DescriptorMatrix;
    if (q.dimensions !== t.dimensions) {
      throw new TypeError("descriptor dimensions must match");
    }
  } else {
    const q = query.descriptors as BinaryDescriptorSet;
    const t = target.descriptors as BinaryDescriptorSet;
    if (q.bits !== t.bits) {
      throw new TypeError("descriptor bit lengths must match");
    }
  }
}

export function matchSignaturesWithIndexes(
  query: ImageSignature,
  target: ImageSignature,
  queryIndex: DescriptorIndex<number> | undefined,
  targetIndex: DescriptorIndex<number> | undefined,
  options: ResolvedMatchOptions,
): SignatureMatchList {
  if (
    query.descriptors.size === 0 ||
    target.descriptors.size === 0 ||
    targetIndex === undefined
  ) {
    return emptyMatchList();
  }
  const targetBefore = targetIndex.stats().distanceEvaluations;
  const queryBefore =
    queryIndex === undefined ? 0 : queryIndex.stats().distanceEvaluations;
  const forwardMatches = targetIndex.knnBatch(
    query.descriptors,
    searchOptions(options, 2),
  );
  const survivors: MatchCandidate[] = [];
  for (
    let queryIndexValue = 0;
    queryIndexValue < forwardMatches.length;
    queryIndexValue++
  ) {
    const neighbors = forwardMatches[queryIndexValue] as DescriptorMatch<number>[];
    if (neighbors.length < 2) {
      continue;
    }
    const first = neighbors[0] as DescriptorMatch<number>;
    const second = neighbors[1] as DescriptorMatch<number>;
    const d1 = first.distance;
    const d2 = second.distance;
    if (!Number.isFinite(d1) || !Number.isFinite(d2)) {
      continue;
    }
    const ratio = d2 === 0 ? 1 : d1 / d2;
    if (!(ratio < options.ratio)) {
      continue;
    }
    survivors.push({
      queryIndex: queryIndexValue,
      trainIndex: first.index,
      distance: d1,
      ratio,
    });
  }

  let afterMutual = survivors;
  if (options.crossCheck && survivors.length > 0 && queryIndex !== undefined) {
    const forwardLookup = new HashMap<string, number>();
    for (const survivor of survivors) {
      forwardLookup.set(
        `${survivor.queryIndex}:${survivor.trainIndex}`,
        1,
      );
    }
    const uniqueTrain: number[] = [];
    const seenTrain = new Set<number>();
    for (const survivor of survivors) {
      if (!seenTrain.has(survivor.trainIndex)) {
        seenTrain.add(survivor.trainIndex);
        uniqueTrain.push(survivor.trainIndex);
      }
    }
    const reverseNearest = new HashMap<number, number>();
    for (const trainIndex of uniqueTrain) {
      const neighbors = queryIndex.knn(
        target.descriptors.row(trainIndex),
        searchOptions(options, 1),
      );
      if (neighbors.length > 0) {
        reverseNearest.set(
          trainIndex,
          (neighbors[0] as DescriptorMatch<number>).index,
        );
      }
    }
    const mutual: MatchCandidate[] = [];
    for (const survivor of survivors) {
      const pairKey = `${survivor.queryIndex}:${survivor.trainIndex}`;
      if (
        forwardLookup.has(pairKey) &&
        reverseNearest.get(survivor.trainIndex) === survivor.queryIndex
      ) {
        mutual.push(survivor);
      }
    }
    afterMutual = mutual;
  }
  const mutualMatches = afterMutual.length;

  let final = afterMutual;
  if (options.consistent && afterMutual.length > 0) {
    const queryKeypoints = query.keypoints;
    const targetKeypoints = target.keypoints;
    const kept: MatchCandidate[] = [];
    const lowerScale = 1 / options.maxScaleRatio;
    for (const survivor of afterMutual) {
      const qk = queryKeypoints.get(survivor.queryIndex);
      const tk = targetKeypoints.get(survivor.trainIndex);
      const angleDelta = Math.abs(
        wrapAngle(tk.orientation - qk.orientation),
      );
      if (angleDelta > options.maxAngleDelta) {
        continue;
      }
      if (!(qk.scale > 0) || !(tk.scale > 0)) {
        continue;
      }
      const scaleRatio = tk.scale / qk.scale;
      if (scaleRatio < lowerScale || scaleRatio > options.maxScaleRatio) {
        continue;
      }
      kept.push(survivor);
    }
    final = kept;
  }

  const sorted = final.slice().sort((left, right) => {
    if (left.ratio !== right.ratio) {
      return left.ratio - right.ratio;
    }
    if (left.queryIndex !== right.queryIndex) {
      return left.queryIndex - right.queryIndex;
    }
    return left.trainIndex - right.trainIndex;
  });
  const queryIndexArray = new Int32Array(sorted.length);
  const targetIndexArray = new Int32Array(sorted.length);
  const distanceArray = new Float32Array(sorted.length);
  const ratioArray = new Float32Array(sorted.length);
  for (let index = 0; index < sorted.length; index++) {
    const entry = sorted[index] as MatchCandidate;
    queryIndexArray[index] = entry.queryIndex;
    targetIndexArray[index] = entry.trainIndex;
    distanceArray[index] = entry.distance;
    ratioArray[index] = entry.ratio;
  }
  const targetAfter = targetIndex.stats().distanceEvaluations;
  const queryAfter =
    queryIndex === undefined ? 0 : queryIndex.stats().distanceEvaluations;
  return {
    size: sorted.length,
    queryIndex: queryIndexArray,
    targetIndex: targetIndexArray,
    distance: distanceArray,
    ratio: ratioArray,
    ratioMatches: survivors.length,
    mutualMatches,
    distanceEvaluations:
      targetAfter - targetBefore + (queryAfter - queryBefore),
  };
}

function transpose3(m: ArrayLike<number>): Float64Array {
  return new Float64Array([
    m[0] as number,
    m[3] as number,
    m[6] as number,
    m[1] as number,
    m[4] as number,
    m[7] as number,
    m[2] as number,
    m[5] as number,
    m[8] as number,
  ]);
}

function multiply3(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const result = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum +=
          (a[row * 3 + k] as number) * (b[k * 3 + column] as number);
      }
      result[row * 3 + column] = sum;
    }
  }
  return result;
}

function det3(m: ArrayLike<number>): number {
  const a = m[0] as number;
  const b = m[1] as number;
  const c = m[2] as number;
  const d = m[3] as number;
  const e = m[4] as number;
  const f = m[5] as number;
  const g = m[6] as number;
  const h = m[7] as number;
  const i = m[8] as number;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

function invert3(m: ArrayLike<number>): Float64Array | undefined {
  const determinant = det3(m);
  if (!Number.isFinite(determinant) || Math.abs(determinant) <= 1e-15) {
    return undefined;
  }
  const a = m[0] as number;
  const b = m[1] as number;
  const c = m[2] as number;
  const d = m[3] as number;
  const e = m[4] as number;
  const f = m[5] as number;
  const g = m[6] as number;
  const h = m[7] as number;
  const i = m[8] as number;
  const inverse = 1 / determinant;
  return new Float64Array([
    (e * i - f * h) * inverse,
    (c * h - b * i) * inverse,
    (b * f - c * e) * inverse,
    (f * g - d * i) * inverse,
    (a * i - c * g) * inverse,
    (c * d - a * f) * inverse,
    (d * h - e * g) * inverse,
    (b * g - a * h) * inverse,
    (a * e - b * d) * inverse,
  ]);
}

function multiplyMatVec3(
  m: ArrayLike<number>,
  x: number,
  y: number,
  z: number,
): [number, number, number] {
  return [
    (m[0] as number) * x + (m[1] as number) * y + (m[2] as number) * z,
    (m[3] as number) * x + (m[4] as number) * y + (m[5] as number) * z,
    (m[6] as number) * x + (m[7] as number) * y + (m[8] as number) * z,
  ];
}

function canonicalizeProjective(matrix: Float64Array): Float64Array {
  let norm = 0;
  for (let index = 0; index < 9; index++) {
    norm += (matrix[index] as number) ** 2;
  }
  norm = Math.sqrt(norm);
  if (!(norm > 0) || !Number.isFinite(norm)) {
    return new Float64Array(9);
  }
  const result = new Float64Array(9);
  for (let index = 0; index < 9; index++) {
    result[index] = (matrix[index] as number) / norm;
  }
  for (let index = 0; index < 9; index++) {
    if (Math.abs(result[index] as number) > 1e-9) {
      if ((result[index] as number) < 0) {
        for (let other = 0; other < 9; other++) {
          result[other] = -(result[other] as number);
        }
      }
      break;
    }
  }
  return result;
}

function isZeroMatrix(matrix: Float64Array): boolean {
  for (let index = 0; index < 9; index++) {
    if ((matrix[index] as number) !== 0) {
      return false;
    }
  }
  return true;
}

function isFiniteMatrix(matrix: Float64Array): boolean {
  if (matrix.length !== 9) {
    return false;
  }
  for (let index = 0; index < 9; index++) {
    if (!Number.isFinite(matrix[index])) {
      return false;
    }
  }
  return true;
}

function buildCoordinates(
  matches: SignatureMatchList,
  query: ImageSignature,
  target: ImageSignature,
): { a: Float64Array; b: Float64Array } {
  const a = new Float64Array(matches.size * 2);
  const b = new Float64Array(matches.size * 2);
  for (let index = 0; index < matches.size; index++) {
    const q = query.keypoints.get(matches.queryIndex[index] as number);
    const t = target.keypoints.get(matches.targetIndex[index] as number);
    a[index * 2] = q.x;
    a[index * 2 + 1] = q.y;
    b[index * 2] = t.x;
    b[index * 2 + 1] = t.y;
  }
  return { a, b };
}

function hartleyNormalize(
  points: Float64Array,
  indices: ArrayLike<number>,
): { transform: Float64Array; normalized: Float64Array } | undefined {
  const count = indices.length;
  if (count === 0) {
    return undefined;
  }
  let sumX = 0;
  let sumY = 0;
  for (let index = 0; index < count; index++) {
    const source = (indices[index] as number) * 2;
    sumX += points[source] as number;
    sumY += points[source + 1] as number;
  }
  const meanX = sumX / count;
  const meanY = sumY / count;
  let meanDistance = 0;
  for (let index = 0; index < count; index++) {
    const source = (indices[index] as number) * 2;
    meanDistance += Math.hypot(
      (points[source] as number) - meanX,
      (points[source + 1] as number) - meanY,
    );
  }
  meanDistance /= count;
  if (!(meanDistance > 1e-12) || !Number.isFinite(meanDistance)) {
    return undefined;
  }
  const scale = Math.SQRT2 / meanDistance;
  const transform = new Float64Array([
    scale,
    0,
    -scale * meanX,
    0,
    scale,
    -scale * meanY,
    0,
    0,
    1,
  ]);
  const normalized = new Float64Array(count * 2);
  for (let index = 0; index < count; index++) {
    const source = (indices[index] as number) * 2;
    normalized[index * 2] =
      scale * ((points[source] as number) - meanX);
    normalized[index * 2 + 1] =
      scale * ((points[source + 1] as number) - meanY);
  }
  return { transform, normalized };
}

function fitHomographyNormalized(
  a: Float64Array,
  b: Float64Array,
  indices: ArrayLike<number>,
): Float64Array | undefined {
  const count = indices.length;
  if (count < 4) {
    return undefined;
  }
  const left = hartleyNormalize(a, indices);
  const right = hartleyNormalize(b, indices);
  if (left === undefined || right === undefined) {
    return undefined;
  }
  const rows = count * 2;
  const matrix = new Float64Array(rows * 9);
  for (let position = 0; position < count; position++) {
    const x = left.normalized[position * 2] as number;
    const y = left.normalized[position * 2 + 1] as number;
    const u = right.normalized[position * 2] as number;
    const v = right.normalized[position * 2 + 1] as number;
    const base = position * 2 * 9;
    matrix[base] = -x;
    matrix[base + 1] = -y;
    matrix[base + 2] = -1;
    matrix[base + 6] = u * x;
    matrix[base + 7] = u * y;
    matrix[base + 8] = u;
    const second = base + 9;
    matrix[second + 3] = -x;
    matrix[second + 4] = -y;
    matrix[second + 5] = -1;
    matrix[second + 6] = v * x;
    matrix[second + 7] = v * y;
    matrix[second + 8] = v;
  }
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(rows, 9, matrix), {
      full: true,
    });
  } catch {
    return undefined;
  }
  const v = svd.v().toArray();
  const normalizedH = new Float64Array(9);
  for (let row = 0; row < 9; row++) {
    normalizedH[row] = v[row * 9 + 8] as number;
  }
  const rightInverse = invert3(right.transform);
  if (rightInverse === undefined) {
    return undefined;
  }
  const h = multiply3(multiply3(rightInverse, normalizedH), left.transform);
  const result = canonicalizeProjective(h);
  if (!isFiniteMatrix(result) || isZeroMatrix(result)) {
    return undefined;
  }
  return result;
}

function similarityMatrix(
  a: number,
  b: number,
  tx: number,
  ty: number,
): Float64Array {
  return new Float64Array([a, -b, tx, b, a, ty, 0, 0, 1]);
}

function fitSimilarityMinimal(
  aPoints: Float64Array,
  bPoints: Float64Array,
  sample: ArrayLike<number>,
): Float64Array | undefined {
  if (sample.length !== 2) {
    return undefined;
  }
  const i0 = sample[0] as number;
  const i1 = sample[1] as number;
  const x1 = aPoints[i0 * 2] as number;
  const y1 = aPoints[i0 * 2 + 1] as number;
  const x2 = aPoints[i1 * 2] as number;
  const y2 = aPoints[i1 * 2 + 1] as number;
  const u1 = bPoints[i0 * 2] as number;
  const v1 = bPoints[i0 * 2 + 1] as number;
  const u2 = bPoints[i1 * 2] as number;
  const v2 = bPoints[i1 * 2 + 1] as number;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const du = u2 - u1;
  const dv = v2 - v1;
  const denominator = dx * dx + dy * dy;
  if (!(denominator > 1e-18) || !Number.isFinite(denominator)) {
    return undefined;
  }
  const a = (dx * du + dy * dv) / denominator;
  const b = (dx * dv - dy * du) / denominator;
  const scale = Math.hypot(a, b);
  if (!(scale > 1e-12) || !Number.isFinite(scale)) {
    return undefined;
  }
  const tx = u1 - a * x1 + b * y1;
  const ty = v1 - b * x1 - a * y1;
  if (!Number.isFinite(tx) || !Number.isFinite(ty)) {
    return undefined;
  }
  return similarityMatrix(a, b, tx, ty);
}

function refitSimilarity(
  aPoints: Float64Array,
  bPoints: Float64Array,
  indices: ArrayLike<number>,
): Float64Array | undefined {
  const count = indices.length;
  if (count < 2) {
    return undefined;
  }
  const matrix = new Float64Array(count * 2 * 4);
  const rhs = new Float64Array(count * 2);
  for (let position = 0; position < count; position++) {
    const matchIndex = indices[position] as number;
    const x = aPoints[matchIndex * 2] as number;
    const y = aPoints[matchIndex * 2 + 1] as number;
    const u = bPoints[matchIndex * 2] as number;
    const v = bPoints[matchIndex * 2 + 1] as number;
    const base = position * 2 * 4;
    matrix[base] = x;
    matrix[base + 1] = -y;
    matrix[base + 2] = 1;
    matrix[base + 3] = 0;
    rhs[position * 2] = u;
    const second = base + 4;
    matrix[second] = y;
    matrix[second + 1] = x;
    matrix[second + 2] = 0;
    matrix[second + 3] = 1;
    rhs[position * 2 + 1] = v;
  }
  let solution: Float64Array;
  try {
    const qr = new QRFactorization(new DenseMatrix(count * 2, 4, matrix));
    solution = qr.leastSquares(rhs);
  } catch {
    return undefined;
  }
  if (solution.length !== 4) {
    return undefined;
  }
  const a = solution[0] as number;
  const b = solution[1] as number;
  const tx = solution[2] as number;
  const ty = solution[3] as number;
  if (
    !Number.isFinite(a) ||
    !Number.isFinite(b) ||
    !Number.isFinite(tx) ||
    !Number.isFinite(ty) ||
    !(Math.hypot(a, b) > 1e-12)
  ) {
    return undefined;
  }
  return similarityMatrix(a, b, tx, ty);
}

function symTransferResidualSquared(
  model: Float64Array,
  inverse: Float64Array,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const projected = multiplyMatVec3(model, ax, ay, 1);
  const back = multiplyMatVec3(inverse, bx, by, 1);
  if (
    Math.abs(projected[2]) <= 1e-12 ||
    Math.abs(back[2]) <= 1e-12
  ) {
    return Number.POSITIVE_INFINITY;
  }
  const px = projected[0] / projected[2];
  const py = projected[1] / projected[2];
  const qx = back[0] / back[2];
  const qy = back[1] / back[2];
  const forward = (px - bx) ** 2 + (py - by) ** 2;
  const backward = (qx - ax) ** 2 + (qy - ay) ** 2;
  return 0.5 * (forward + backward);
}

function isDegenerateHomographySample(
  a: Float64Array,
  b: Float64Array,
  sample: ArrayLike<number>,
): boolean {
  const count = sample.length;
  if (count < 3) {
    return true;
  }
  for (let side = 0; side < 2; side++) {
    const points = side === 0 ? a : b;
    let minPairSquared = Number.POSITIVE_INFINITY;
    let maxPairSquared = 0;
    for (let i = 0; i < count; i++) {
      const pi = (sample[i] as number) * 2;
      const xi = points[pi] as number;
      const yi = points[pi + 1] as number;
      if (!Number.isFinite(xi) || !Number.isFinite(yi)) {
        return true;
      }
      for (let j = i + 1; j < count; j++) {
        const pj = (sample[j] as number) * 2;
        const dx = (points[pj] as number) - xi;
        const dy = (points[pj + 1] as number) - yi;
        const squared = dx * dx + dy * dy;
        if (squared < minPairSquared) {
          minPairSquared = squared;
        }
        if (squared > maxPairSquared) {
          maxPairSquared = squared;
        }
      }
    }
    if (
      !(maxPairSquared > 1e-18) ||
      minPairSquared < 0.02 * 0.02 * maxPairSquared
    ) {
      return true;
    }
    for (let i = 0; i < count; i++) {
      const pi = (sample[i] as number) * 2;
      const x1 = points[pi] as number;
      const y1 = points[pi + 1] as number;
      for (let j = i + 1; j < count; j++) {
        const pj = (sample[j] as number) * 2;
        const x2 = points[pj] as number;
        const y2 = points[pj + 1] as number;
        const dx12 = x2 - x1;
        const dy12 = y2 - y1;
        const length12 = dx12 * dx12 + dy12 * dy12;
        for (let k = j + 1; k < count; k++) {
          const pk = (sample[k] as number) * 2;
          const x3 = points[pk] as number;
          const y3 = points[pk + 1] as number;
          const cross = dx12 * (y3 - y1) - dy12 * (x3 - x1);
          if (Math.abs(cross) <= 1e-9 * Math.max(1, length12)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

interface HypothesisFitter {
  readonly sampleSize: number;
  degenerate(sample: ArrayLike<number>): boolean;
  fit(sample: ArrayLike<number>): Float64Array | undefined;
  refit(inliers: ArrayLike<number>): Float64Array | undefined;
  residualSquared(model: Float64Array, matchIndex: number): number;
}

interface RansacOutcome {
  model: Float64Array | undefined;
  inliers: BitSet;
  count: number;
  residualRms: number;
  iterations: number;
}

function scoreModel(
  fitter: HypothesisFitter,
  model: Float64Array,
  matchCount: number,
  thresholdSquared: number,
): { inliers: BitSet; count: number; residualSum: number } {
  const inliers = new BitSet(matchCount);
  let count = 0;
  let residualSum = 0;
  for (let index = 0; index < matchCount; index++) {
    const residual = fitter.residualSquared(model, index);
    if (
      Number.isFinite(residual) &&
      residual >= 0 &&
      residual <= thresholdSquared
    ) {
      inliers.add(index);
      count++;
      residualSum += residual;
    }
  }
  return { inliers, count, residualSum };
}

function sampleIndices(
  rng: SeededRandom,
  poolSize: number,
  sampleSize: number,
): Int32Array {
  const pool = new Int32Array(poolSize);
  for (let index = 0; index < poolSize; index++) {
    pool[index] = index;
  }
  for (let index = 0; index < sampleSize; index++) {
    const swap = rng.integer(index, poolSize);
    const temporary = pool[index] as number;
    pool[index] = pool[swap] as number;
    pool[swap] = temporary;
  }
  const sample = pool.slice(0, sampleSize);
  sample.sort();
  return sample;
}

function runRansac(
  fitter: HypothesisFitter,
  matchCount: number,
  thresholdSquared: number,
  options: ResolvedVerifyOptions,
): RansacOutcome {
  const sampleSize = fitter.sampleSize;
  const empty = new BitSet(matchCount);
  if (matchCount < sampleSize) {
    return {
      model: undefined,
      inliers: empty,
      count: 0,
      residualRms: Number.POSITIVE_INFINITY,
      iterations: 0,
    };
  }
  const rng = new SeededRandom(options.seed);
  let bestModel: Float64Array | undefined;
  let bestInliers = empty;
  let bestCount = 0;
  let iterations = 0;
  let dynamicMax = options.maxIterations;
  while (iterations < Math.min(options.maxIterations, dynamicMax)) {
    iterations++;
    const sample = sampleIndices(rng, matchCount, sampleSize);
    if (fitter.degenerate(sample)) {
      continue;
    }
    let model: Float64Array | undefined;
    try {
      model = fitter.fit(sample);
    } catch {
      model = undefined;
    }
    if (model === undefined || !isFiniteMatrix(model)) {
      continue;
    }
    const scored = scoreModel(fitter, model, matchCount, thresholdSquared);
    if (scored.count > bestCount) {
      let candidateModel = model;
      let candidateScore = scored;
      for (let sweep = 0; sweep < 4; sweep++) {
        if (candidateScore.count < sampleSize) {
          break;
        }
        let refined: Float64Array | undefined;
        try {
          refined = fitter.refit(candidateScore.inliers.toArray());
        } catch {
          refined = undefined;
        }
        if (refined === undefined || !isFiniteMatrix(refined)) {
          break;
        }
        const refinedScore = scoreModel(
          fitter,
          refined,
          matchCount,
          thresholdSquared,
        );
        if (refinedScore.count > candidateScore.count) {
          candidateModel = refined;
          candidateScore = refinedScore;
        } else {
          break;
        }
      }
      bestModel = candidateModel;
      bestInliers = candidateScore.inliers;
      bestCount = candidateScore.count;
      const ratio = bestCount / matchCount;
      const success = Math.pow(ratio, sampleSize);
      let needed = 1;
      if (success > 0 && success < 1) {
        const denominator = Math.log1p(-success);
        if (denominator < 0 && Number.isFinite(denominator)) {
          const estimate = Math.log1p(-options.confidence) / denominator;
          if (Number.isFinite(estimate) && estimate > 0) {
            needed = Math.max(1, Math.ceil(estimate));
          }
        }
      }
      dynamicMax = Math.min(options.maxIterations, needed);
      if (bestCount >= matchCount) {
        break;
      }
    }
  }
  if (bestModel === undefined) {
    return {
      model: undefined,
      inliers: empty,
      count: 0,
      residualRms: Number.POSITIVE_INFINITY,
      iterations,
    };
  }
  let residualRms = 0;
  if (bestCount > 0) {
    let sum = 0;
    for (const index of bestInliers) {
      sum += fitter.residualSquared(bestModel, index);
    }
    residualRms = Math.sqrt(sum / bestCount);
  }
  return {
    model: bestModel,
    inliers: bestInliers,
    count: bestCount,
    residualRms,
    iterations,
  };
}

interface HoughVote extends MatchCandidate {
  tx: number;
  ty: number;
  logScale: number;
  theta: number;
  weight: number;
}

function houghVerify(
  matches: SignatureMatchList,
  query: ImageSignature,
  target: ImageSignature,
  aPoints: Float64Array,
  bPoints: Float64Array,
  options: ResolvedVerifyOptions,
): RansacOutcome {
  const empty = new BitSet(matches.size);
  const votes: HoughVote[] = [];
  let referenceTheta = 0;
  if (matches.size > 0) {
    const firstQuery = query.keypoints.get(matches.queryIndex[0] as number);
    const firstTarget = target.keypoints.get(matches.targetIndex[0] as number);
    referenceTheta = wrapAngle(firstTarget.orientation - firstQuery.orientation);
  }
  for (let index = 0; index < matches.size; index++) {
    const qIndex = matches.queryIndex[index] as number;
    const tIndex = matches.targetIndex[index] as number;
    const qk = query.keypoints.get(qIndex);
    const tk = target.keypoints.get(tIndex);
    if (!(qk.scale > 0) || !(tk.scale > 0)) {
      continue;
    }
    const scale = tk.scale / qk.scale;
    if (!(scale > 0) || !Number.isFinite(scale)) {
      continue;
    }
    const theta = wrapAngle(tk.orientation - qk.orientation);
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    const tx = tk.x - scale * (cos * qk.x - sin * qk.y);
    const ty = tk.y - scale * (sin * qk.x + cos * qk.y);
    if (!Number.isFinite(tx) || !Number.isFinite(ty)) {
      continue;
    }
    votes.push({
      queryIndex: qIndex,
      trainIndex: tIndex,
      distance: matches.distance[index] as number,
      ratio: matches.ratio[index] as number,
      tx,
      ty,
      logScale: Math.log(scale),
      theta,
      weight: 1,
    });
  }
  if (votes.length === 0) {
    return {
      model: undefined,
      inliers: empty,
      count: 0,
      residualRms: Number.POSITIVE_INFINITY,
      iterations: 0,
    };
  }

  const ranges = (values: number[], minSpan: number) => {
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const value of values) {
      if (value < min) min = value;
      if (value > max) max = value;
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      min = -1;
      max = 1;
    }
    if (max - min < minSpan) {
      const mid = 0.5 * (min + max);
      min = mid - minSpan / 2;
      max = mid + minSpan / 2;
    }
    const pad = (max - min) * 0.05;
    return { min: min - pad, max: max + pad };
  };

  const thetaDeltas = votes.map((vote) => wrapAngle(vote.theta - referenceTheta));
  const txRange = ranges(
    votes.map((vote) => vote.tx),
    1,
  );
  const tyRange = ranges(
    votes.map((vote) => vote.ty),
    1,
  );
  const scaleRange = ranges(
    votes.map((vote) => vote.logScale),
    0.2,
  );
  const thetaRange = ranges(thetaDeltas, 0.2);
  const bins = options.houghBins;
  const accumulator = new HoughAccumulator([
    { min: txRange.min, max: txRange.max, bins: bins[0] },
    { min: tyRange.min, max: tyRange.max, bins: bins[1] },
    { min: scaleRange.min, max: scaleRange.max, bins: bins[2] },
    { min: thetaRange.min, max: thetaRange.max, bins: bins[3] },
  ]);
  for (let index = 0; index < votes.length; index++) {
    const vote = votes[index] as HoughVote;
    accumulator.vote(
      [vote.tx, vote.ty, vote.logScale, thetaDeltas[index] as number],
      vote.weight,
    );
  }
  let peaks = accumulator.peaks({ k: 8, threshold: 1, suppressionRadius: 1 });
  if (peaks.length === 0) {
    peaks = accumulator.peaks({ k: 8, threshold: 0, suppressionRadius: 1 });
  }
  if (peaks.length === 0) {
    return {
      model: undefined,
      inliers: empty,
      count: 0,
      residualRms: Number.POSITIVE_INFINITY,
      iterations: 0,
    };
  }

  const widths = [
    (txRange.max - txRange.min) / bins[0],
    (tyRange.max - tyRange.min) / bins[1],
    (scaleRange.max - scaleRange.min) / bins[2],
    (thetaRange.max - thetaRange.min) / bins[3],
  ];
  const inverseCache = new Map<Float64Array, Float64Array | undefined>();
  const inverseFor = (model: Float64Array): Float64Array | undefined => {
    if (inverseCache.has(model)) {
      return inverseCache.get(model);
    }
    const inverse = invert3(model);
    inverseCache.set(model, inverse);
    return inverse;
  };
  const fitter: HypothesisFitter = {
    sampleSize: 2,
    degenerate: () => false,
    fit: (sample) => fitSimilarityMinimal(aPoints, bPoints, sample),
    refit: (inliers) => refitSimilarity(aPoints, bPoints, inliers),
    residualSquared: (model, matchIndex) => {
      const inverse = inverseFor(model);
      if (inverse === undefined) {
        return Number.POSITIVE_INFINITY;
      }
      return symTransferResidualSquared(
        model,
        inverse,
        aPoints[matchIndex * 2] as number,
        aPoints[matchIndex * 2 + 1] as number,
        bPoints[matchIndex * 2] as number,
        bPoints[matchIndex * 2 + 1] as number,
      );
    },
  };
  const matchLookup = buildMatchIndexLookup(matches);
  const thresholdSquared = options.threshold * options.threshold;
  let bestModel: Float64Array | undefined;
  let bestInliers = empty;
  let bestCount = 0;

  for (const peak of peaks) {
    const parameters = peak.parameters;
    const tx = parameters[0] as number;
    const ty = parameters[1] as number;
    const logScale = parameters[2] as number;
    const thetaDelta = parameters[3] as number;
    const scale = Math.exp(logScale);
    if (!(scale > 0) || !Number.isFinite(scale)) {
      continue;
    }
    const theta = wrapAngle(referenceTheta + thetaDelta);
    const a = scale * Math.cos(theta);
    const b = scale * Math.sin(theta);
    let model = similarityMatrix(a, b, tx, ty);

    const localIndices: number[] = [];
    for (let index = 0; index < votes.length; index++) {
      const vote = votes[index] as HoughVote;
      const deltaTheta = wrapAngle(
        thetaDeltas[index] as number - thetaDelta,
      );
      if (
        Math.abs(vote.tx - tx) <= 1.5 * (widths[0] as number) &&
        Math.abs(vote.ty - ty) <= 1.5 * (widths[1] as number) &&
        Math.abs(vote.logScale - logScale) <= 1.5 * (widths[2] as number) &&
        Math.abs(deltaTheta) <= 1.5 * (widths[3] as number)
      ) {
        const matchIndex = matchLookup.get(
          `${vote.queryIndex}:${vote.trainIndex}`,
        );
        if (matchIndex !== undefined) {
          localIndices.push(matchIndex);
        }
      }
    }
    if (localIndices.length >= 2) {
      const refined = refitSimilarity(aPoints, bPoints, localIndices);
      if (refined !== undefined) {
        model = refined;
      }
    }
    const scored = scoreModel(fitter, model, matches.size, thresholdSquared);
    if (
      scored.count > bestCount ||
      (scored.count === bestCount && scored.count > 0 && bestModel === undefined)
    ) {
      bestModel = model;
      bestInliers = scored.inliers;
      bestCount = scored.count;
    }
  }
  if (bestModel === undefined) {
    return {
      model: undefined,
      inliers: empty,
      count: 0,
      residualRms: Number.POSITIVE_INFINITY,
      iterations: peaks.length,
    };
  }
  if (bestCount >= 2) {
    const refined = refitSimilarity(aPoints, bPoints, bestInliers.toArray());
    if (refined !== undefined) {
      const refinedScore = scoreModel(
        fitter,
        refined,
        matches.size,
        thresholdSquared,
      );
      if (refinedScore.count >= bestCount) {
        bestModel = refined;
        bestInliers = refinedScore.inliers;
        bestCount = refinedScore.count;
      }
    }
  }
  let residualRms = 0;
  if (bestCount > 0) {
    let sum = 0;
    for (const index of bestInliers) {
      sum += fitter.residualSquared(bestModel, index);
    }
    residualRms = Math.sqrt(sum / bestCount);
  }
  return {
    model: bestModel,
    inliers: bestInliers,
    count: bestCount,
    residualRms,
    iterations: peaks.length,
  };
}

function buildMatchIndexLookup(
  matches: SignatureMatchList,
): Map<string, number> {
  const lookup = new Map<string, number>();
  for (let index = 0; index < matches.size; index++) {
    const key = `${matches.queryIndex[index]}:${matches.targetIndex[index]}`;
    if (!lookup.has(key)) {
      lookup.set(key, index);
    }
  }
  return lookup;
}

function cellOf(x: number, y: number, width: number, height: number, grid: number): number {
  const cx = Math.min(
    grid - 1,
    Math.max(0, Math.floor((x / width) * grid)),
  );
  const cy = Math.min(
    grid - 1,
    Math.max(0, Math.floor((y / height) * grid)),
  );
  return cy * grid + cx;
}

function computeCoverage(
  query: ImageSignature,
  inliers: BitSet,
  matches: SignatureMatchList,
  grid: number,
  matchedOnly: boolean,
): number {
  const cells = grid * grid;
  const occupied = new BitSet(cells);
  if (matchedOnly) {
    for (let index = 0; index < matches.size; index++) {
      const kp = query.keypoints.get(matches.queryIndex[index] as number);
      occupied.add(cellOf(kp.x, kp.y, query.width, query.height, grid));
    }
  } else {
    for (let index = 0; index < query.keypoints.size; index++) {
      const kp = query.keypoints.get(index);
      occupied.add(cellOf(kp.x, kp.y, query.width, query.height, grid));
    }
  }
  if (occupied.size === 0) {
    return 0;
  }
  const covered = new BitSet(cells);
  let anyInlier = false;
  for (const matchIndex of inliers) {
    anyInlier = true;
    const kp = query.keypoints.get(
      matches.queryIndex[matchIndex] as number,
    );
    covered.add(cellOf(kp.x, kp.y, query.width, query.height, grid));
  }
  if (!anyInlier) {
    return 0;
  }
  return occupied.intersection(covered).size / occupied.size;
}

function buildMatchScore(params: {
  inliers: number;
  ratioMatches: number;
  mutualMatches: number;
  matches: number;
  coverage: number;
  residualRms: number;
  threshold: number;
  verified: boolean;
}): MatchScore {
  const inlierRatio =
    params.matches === 0 ? 0 : params.inliers / params.matches;
  let quality = 0;
  if (params.verified) {
    const saturation =
      params.inliers === 0 ? 0 : params.inliers / (params.inliers + 8);
    const fit =
      Number.isFinite(params.residualRms)
        ? 1 / (1 + params.residualRms / params.threshold)
        : 0;
    quality =
      saturation * inlierRatio * Math.sqrt(params.coverage) * fit;
    if (!Number.isFinite(quality) || quality < 0) {
      quality = 0;
    } else if (quality > 1) {
      quality = 1;
    }
  }
  return {
    quality,
    inliers: params.inliers,
    matches: params.matches,
    ratioMatches: params.ratioMatches,
    mutualMatches: params.mutualMatches,
    inlierRatio,
    coverage: params.coverage,
    residualRms: params.residualRms,
  };
}

export interface VerificationOutcome {
  verified: boolean;
  score: MatchScore;
  transform?: Float64Array;
  model?: "homography" | "similarity";
  inlierPairs?: { query: Int32Array; target: Int32Array };
}

export function verifyMatches(
  matches: SignatureMatchList,
  query: ImageSignature,
  target: ImageSignature,
  options: ResolvedVerifyOptions,
): VerificationOutcome {
  const threshold = options.threshold;
  if (options.method === "none") {
    const all = new BitSet(matches.size);
    for (let index = 0; index < matches.size; index++) {
      all.add(index);
    }
    const count = all.size;
    const inlierRatio = matches.size === 0 ? 0 : count / matches.size;
    const verified =
      count >= options.minInliers && inlierRatio >= options.minInlierRatio;
    const coverage = computeCoverage(
      query,
      all,
      matches,
      options.coverageGrid,
      true,
    );
    const score = buildMatchScore({
      inliers: count,
      ratioMatches: matches.ratioMatches,
      mutualMatches: matches.mutualMatches,
      matches: matches.size,
      coverage,
      residualRms: 0,
      threshold,
      verified,
    });
    return {
      verified,
      score,
      inlierPairs: {
        query: matches.queryIndex.slice(),
        target: matches.targetIndex.slice(),
      },
    };
  }

  if (matches.size === 0) {
    const score = buildMatchScore({
      inliers: 0,
      ratioMatches: matches.ratioMatches,
      mutualMatches: matches.mutualMatches,
      matches: matches.size,
      coverage: 0,
      residualRms: Number.POSITIVE_INFINITY,
      threshold,
      verified: false,
    });
    return { verified: false, score };
  }

  const { a, b } = buildCoordinates(matches, query, target);
  let outcome: RansacOutcome;
  if (options.method === "homography") {
    const residualCache = new Map<Float64Array, Float64Array>();
    const inverseFor = (model: Float64Array): Float64Array | undefined => {
      const cached = residualCache.get(model);
      if (cached !== undefined) {
        return cached;
      }
      const inverse = invert3(model);
      if (inverse !== undefined) {
        residualCache.set(model, inverse);
      }
      return inverse;
    };
    const fitter: HypothesisFitter = {
      sampleSize: 4,
      degenerate: (sample) => isDegenerateHomographySample(a, b, sample),
      fit: (sample) => fitHomographyNormalized(a, b, sample),
      refit: (inliers) => fitHomographyNormalized(a, b, inliers),
      residualSquared: (model, matchIndex) => {
        const inverse = inverseFor(model);
        if (inverse === undefined) {
          return Number.POSITIVE_INFINITY;
        }
        return symTransferResidualSquared(
          model,
          inverse,
          a[matchIndex * 2] as number,
          a[matchIndex * 2 + 1] as number,
          b[matchIndex * 2] as number,
          b[matchIndex * 2 + 1] as number,
        );
      },
    };
    outcome = runRansac(
      fitter,
      matches.size,
      threshold * threshold,
      options,
    );
  } else if (options.method === "similarity") {
    const residualCache = new Map<Float64Array, Float64Array>();
    const inverseFor = (model: Float64Array): Float64Array | undefined => {
      const cached = residualCache.get(model);
      if (cached !== undefined) {
        return cached;
      }
      const inverse = invert3(model);
      if (inverse !== undefined) {
        residualCache.set(model, inverse);
      }
      return inverse;
    };
    const fitter: HypothesisFitter = {
      sampleSize: 2,
      degenerate: (sample) => {
        if (sample.length !== 2) return true;
        const i0 = sample[0] as number;
        const i1 = sample[1] as number;
        const dx = (a[i1 * 2] as number) - (a[i0 * 2] as number);
        const dy = (a[i1 * 2 + 1] as number) - (a[i0 * 2 + 1] as number);
        const du = (b[i1 * 2] as number) - (b[i0 * 2] as number);
        const dv = (b[i1 * 2 + 1] as number) - (b[i0 * 2 + 1] as number);
        return (
          !(dx * dx + dy * dy > 1e-18) ||
          !(du * du + dv * dv > 1e-18)
        );
      },
      fit: (sample) => fitSimilarityMinimal(a, b, sample),
      refit: (inliers) => refitSimilarity(a, b, inliers),
      residualSquared: (model, matchIndex) => {
        const inverse = inverseFor(model);
        if (inverse === undefined) {
          return Number.POSITIVE_INFINITY;
        }
        return symTransferResidualSquared(
          model,
          inverse,
          a[matchIndex * 2] as number,
          a[matchIndex * 2 + 1] as number,
          b[matchIndex * 2] as number,
          b[matchIndex * 2 + 1] as number,
        );
      },
    };
    outcome = runRansac(
      fitter,
      matches.size,
      threshold * threshold,
      options,
    );
  } else {
    outcome = houghVerify(matches, query, target, a, b, options);
  }

  const inliers = outcome.inliers;
  const count = outcome.count;
  const inlierRatio = matches.size === 0 ? 0 : count / matches.size;
  const verified =
    outcome.model !== undefined &&
    count >= options.minInliers &&
    inlierRatio >= options.minInlierRatio;
  const coverage =
    outcome.model === undefined
      ? 0
      : computeCoverage(
          query,
          inliers,
          matches,
          options.coverageGrid,
          false,
        );
  const residualRms =
    outcome.model === undefined
      ? Number.POSITIVE_INFINITY
      : outcome.residualRms;
  const score = buildMatchScore({
    inliers: count,
    ratioMatches: matches.ratioMatches,
    mutualMatches: matches.mutualMatches,
    matches: matches.size,
    coverage,
    residualRms,
    threshold,
    verified,
  });
  const outcomeResult: VerificationOutcome = {
    verified,
    score,
  };
  if (outcome.model !== undefined) {
    outcomeResult.transform = outcome.model;
    outcomeResult.model =
      options.method === "homography" ? "homography" : "similarity";
    const queryIndices: number[] = [];
    const targetIndices: number[] = [];
    for (const matchIndex of inliers) {
      queryIndices.push(matches.queryIndex[matchIndex] as number);
      targetIndices.push(matches.targetIndex[matchIndex] as number);
    }
    outcomeResult.inlierPairs = {
      query: Int32Array.from(queryIndices),
      target: Int32Array.from(targetIndices),
    };
  }
  return outcomeResult;
}

export function matchSignatures(
  query: ImageSignature,
  target: ImageSignature,
  options: ResolvedMatchOptions,
): SignatureMatchList {
  if (query.descriptors.size === 0 || target.descriptors.size === 0) {
    return emptyMatchList();
  }
  const targetIndex = createDescriptorIndex(target.descriptors, options);
  buildDescriptorIndex(targetIndex, target.descriptors);
  const queryIndex =
    options.crossCheck && query.descriptors.size > 0
      ? createDescriptorIndex(query.descriptors, options, true)
      : undefined;
  if (queryIndex !== undefined) {
    buildDescriptorIndex(queryIndex, query.descriptors);
  }
  return matchSignaturesWithIndexes(
    query,
    target,
    queryIndex,
    targetIndex,
    options,
  );
}

export function compareSignaturesInternal(
  queryValue: unknown,
  targetValue: unknown,
  options: MatchOptions & VerifyOptions = {},
): { match: ImageMatch; distanceEvaluations: number } {
  const query = validateSignature(queryValue, "query");
  const target = validateSignature(targetValue, "target");
  if (!isPlainObject(options)) {
    throw new TypeError("options must be an object");
  }
  assertCompatibleSignatures(query, target);
  const binary = descriptorIsBinary(query.descriptors);
  const matchOptions = resolveMatchOptions(options, binary);
  const verifyOptions = resolveVerifyOptions(options);
  const matches = matchSignatures(query, target, matchOptions);
  const verification = verifyMatches(
    matches,
    query,
    target,
    verifyOptions,
  );
  const match: ImageMatch = {
    id: target.id,
    verified: verification.verified,
    score: verification.score,
  };
  if (verification.transform !== undefined) {
    match.transform = verification.transform;
  }
  if (verification.model !== undefined) {
    match.model = verification.model;
  }
  if (verification.inlierPairs !== undefined) {
    match.inlierPairs = verification.inlierPairs;
  }
  return {
    match,
    distanceEvaluations: matches.distanceEvaluations,
  };
}

export function compareSignatures(
  query: ImageSignature,
  target: ImageSignature,
  options: MatchOptions & VerifyOptions = {},
): ImageMatch {
  return compareSignaturesInternal(query, target, options).match;
}
