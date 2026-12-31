import {
  SeededRandom,
  parseSerialized,
  readArray,
  readArray as readRawArray,
  readInteger,
  readNumberValue,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { BitSet } from "../../sets/index.ts";
import { DenseMatrix } from "../../numeric/index.ts";
import { SVDFactorization } from "../../numeric/index.ts";
import {
  PinholeCamera,
  decomposeEssential,
  fivePointEssential,
  selectPoseByCheirality,
  sevenPointFundamental,
  triangulate,
} from "../../reconstruction/index.ts";
import type { PinholeIntrinsics } from "../../reconstruction/index.ts";
import {
  BlockSparseMatrix,
  KeypointSet,
  SE3,
  SchurComplementSolver,
  SO3,
} from "../../vision/index.ts";
import type { Keypoint } from "../../vision/index.ts";
import { MatchSet } from "./matching.ts";
import type {
  BundleAdjustOptions,
  CameraIntrinsics,
  GeometryModel,
  GeometryOptions,
  GeometryResult,
  GeometryStatus,
  RansacSampler,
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

function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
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

function assertFiniteVector(values: ArrayLike<number>, length: number): void {
  if (values.length !== length) {
    throw new RangeError(`vector must have length ${length}`);
  }
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`vector[${index}] must be a finite number`);
    }
  }
}

function checkMatrix(model: Float64Array): boolean {
  if (model.length !== 9) {
    return false;
  }
  for (let index = 0; index < 9; index++) {
    if (!Number.isFinite(model[index])) {
      return false;
    }
  }
  return true;
}

export function transpose3(m: ArrayLike<number>): Float64Array {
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

export function multiply3(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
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

export function det3(m: ArrayLike<number>): number {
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

export function invert3(m: ArrayLike<number>): Float64Array | undefined {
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

function multiplyMatVec3(m: ArrayLike<number>, x: number, y: number, z: number): [number, number, number] {
  return [
    (m[0] as number) * x + (m[1] as number) * y + (m[2] as number) * z,
    (m[3] as number) * x + (m[4] as number) * y + (m[5] as number) * z,
    (m[6] as number) * x + (m[7] as number) * y + (m[8] as number) * z,
  ];
}

function canonicalizeModel(matrix: Float64Array): Float64Array {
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
  let sign = 1;
  for (let index = 0; index < 9; index++) {
    const value = result[index] as number;
    if (Math.abs(value) > 1e-12) {
      sign = value < 0 ? -1 : 1;
      break;
    }
  }
  if (sign < 0) {
    for (let index = 0; index < 9; index++) {
      result[index] = -(result[index] as number);
    }
  }
  return result;
}

function hartleyNormalizePoints(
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

function isDegenerateSample(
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
          const threshold = 1e-9 * Math.max(1, length12);
          if (Math.abs(cross) <= threshold) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

export interface ModelEstimator<M> {
  readonly sampleSize: number;
  fit(sample: Int32Array, matches: MatchSet): M[];
  residual(model: M, match: number): number;
  refit?(inliers: Int32Array, matches: MatchSet): M | undefined;
  degenerate?(sample: Int32Array, matches: MatchSet): boolean;
}

export interface RansacOptions {
  sampler?: RansacSampler;
  threshold: number;
  confidence?: number;
  maxIterations?: number;
  localOptimization?: boolean;
  seed?: number;
}

export interface RansacResult<M> {
  readonly model: M | undefined;
  readonly inliers: BitSet;
  readonly inlierCount: number;
  readonly iterations: number;
  readonly status: GeometryStatus;
  readonly residualSum: number;
}

interface ResolvedRansacOptions {
  sampler: RansacSampler;
  threshold: number;
  thresholdSquared: number;
  confidence: number;
  maxIterations: number;
  localOptimization: boolean;
  seed: number;
}

function resolveRansacOptions(value: unknown): ResolvedRansacOptions {
  const input = assertOptionsObject(value);
  const sampler = input.sampler === undefined ? "prosac" : input.sampler;
  if (sampler !== "ransac" && sampler !== "prosac") {
    throw new TypeError("sampler must be 'ransac' or 'prosac'");
  }
  const threshold = assertFiniteNumber(input.threshold, "threshold");
  if (threshold < 0) {
    throw new RangeError("threshold must be non-negative");
  }
  const confidence =
    input.confidence === undefined
      ? 0.999
      : assertFiniteNumber(input.confidence, "confidence");
  if (!(confidence > 0 && confidence < 1)) {
    throw new RangeError("confidence must be in (0, 1)");
  }
  const maxIterations =
    input.maxIterations === undefined
      ? 10000
      : assertPositiveInteger(input.maxIterations, "maxIterations");
  const localOptimization =
    input.localOptimization === undefined
      ? true
      : input.localOptimization;
  if (typeof localOptimization !== "boolean") {
    throw new TypeError("localOptimization must be a boolean");
  }
  const seed =
    input.seed === undefined ? 0 : assertInteger(input.seed, "seed");
  return {
    sampler,
    threshold,
    thresholdSquared: threshold * threshold,
    confidence,
    maxIterations,
    localOptimization,
    seed,
  };
}

/**
 * Generic RANSAC / PROSAC / LO-RANSAC driver over a {@link ModelEstimator}.
 * Residuals are squared errors; `threshold` is in the same units as the
 * residual's square root, so an observation is an inlier when
 * `residual(model, match) <= threshold²`.
 */
export class Ransac<M> {
  readonly estimator: ModelEstimator<M>;
  private readonly _options: ResolvedRansacOptions;

  constructor(estimator: ModelEstimator<M>, options: RansacOptions) {
    if (
      estimator === null ||
      typeof estimator !== "object" ||
      typeof estimator.fit !== "function" ||
      typeof estimator.residual !== "function" ||
      !Number.isInteger(estimator.sampleSize) ||
      estimator.sampleSize < 1
    ) {
      throw new TypeError("estimator must implement the ModelEstimator contract");
    }
    this.estimator = estimator;
    this._options = resolveRansacOptions(options);
  }

  get options(): ResolvedRansacOptions {
    return { ...this._options };
  }

  private _sample(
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

  private _inliersFor(
    model: M,
    matches: MatchSet,
  ): { inliers: BitSet; count: number; residualSum: number } {
    const n = matches.size;
    const inliers = new BitSet(n);
    let count = 0;
    let residualSum = 0;
    for (let index = 0; index < n; index++) {
      const residual = this.estimator.residual(model, index);
      if (
        Number.isFinite(residual) &&
        residual >= 0 &&
        residual <= this._options.thresholdSquared
      ) {
        inliers.add(index);
        count++;
        residualSum += residual;
      }
    }
    return { inliers, count, residualSum };
  }

  run(matches: MatchSet): RansacResult<M> {
    if (!(matches instanceof MatchSet)) {
      throw new TypeError("matches must be a MatchSet");
    }
    if (matches.validate() !== true) {
      throw new TypeError("matches is malformed");
    }
    const n = matches.size;
    const sampleSize = this.estimator.sampleSize;
    const empty = new BitSet(n);
    if (n < sampleSize) {
      return {
        model: undefined,
        inliers: empty,
        inlierCount: 0,
        iterations: 0,
        status: "degenerate",
        residualSum: 0,
      };
    }
    const options = this._options;
    const rng = new SeededRandom(options.seed);
    let bestModel: M | undefined;
    let bestInliers = empty;
    let bestCount = -1;
    let bestResidualSum = Number.POSITIVE_INFINITY;
    let iterations = 0;
    let dynamicMax = options.maxIterations;
    let sawModel = false;
    const warmup = Math.max(
      sampleSize + 1,
      Math.min(options.maxIterations, Math.min(n, 50)),
    );

    while (iterations < Math.min(options.maxIterations, dynamicMax)) {
      iterations++;
      let poolSize = n;
      if (options.sampler === "prosac") {
        const progress = Math.min(
          1,
          Math.max(0, (iterations - 1) / warmup),
        );
        poolSize = Math.min(
          n,
          sampleSize + Math.floor(progress * (n - sampleSize)),
        );
        if (poolSize < sampleSize) {
          poolSize = sampleSize;
        }
      }
      const sample = this._sample(rng, poolSize, sampleSize);
      if (
        this.estimator.degenerate !== undefined &&
        this.estimator.degenerate(sample, matches)
      ) {
        continue;
      }
      let models: M[];
      try {
        models = this.estimator.fit(sample, matches);
      } catch {
        continue;
      }
      if (!Array.isArray(models) || models.length === 0) {
        continue;
      }
      for (const model of models) {
        if (model instanceof Float64Array && !checkMatrix(model)) {
          continue;
        }
        sawModel = true;
        let scored = this._inliersFor(model, matches);
        let candidateModel = model;
        let improved =
          scored.count > bestCount ||
          (scored.count === bestCount &&
            scored.count > 0 &&
            scored.residualSum < bestResidualSum);
        if (improved && options.localOptimization && this.estimator.refit !== undefined) {
          for (let round = 0; round < 4; round++) {
            if (scored.count < sampleSize) {
              break;
            }
            const inlierIndices = scored.inliers.toArray();
            let refined: M | undefined;
            try {
              refined = this.estimator.refit(
                Int32Array.from(inlierIndices),
                matches,
              );
            } catch {
              refined = undefined;
            }
            if (refined === undefined) {
              break;
            }
            if (refined instanceof Float64Array && !checkMatrix(refined)) {
              break;
            }
            const refinedScore = this._inliersFor(refined, matches);
            const better =
              refinedScore.count > scored.count ||
              (refinedScore.count === scored.count &&
                refinedScore.residualSum < scored.residualSum);
            if (better) {
              candidateModel = refined;
              scored = refinedScore;
              improved = true;
            } else {
              break;
            }
          }
        } else if (improved && scored.count > bestCount) {
          improved = true;
        }
        if (
          improved &&
          (scored.count > bestCount ||
            (scored.count === bestCount &&
              scored.count > 0 &&
              scored.residualSum < bestResidualSum))
        ) {
          bestModel = candidateModel;
          bestInliers = scored.inliers;
          bestCount = scored.count;
          bestResidualSum = scored.residualSum;
          if (bestCount >= n) {
            dynamicMax = iterations;
            break;
          }
          if (bestCount > 0) {
            const ratio = bestCount / n;
            const success =
              ratio >= 1
                ? 1
                : Math.pow(ratio, sampleSize);
            if (success >= 1) {
              dynamicMax = iterations;
            } else {
              const denominator = Math.log(1 - success);
              if (denominator < 0 && Number.isFinite(denominator)) {
                const needed = Math.ceil(
                  Math.log(1 - options.confidence) / denominator,
                );
                if (Number.isFinite(needed) && needed > 0) {
                  dynamicMax = Math.min(dynamicMax, needed);
                }
              }
            }
          }
          if (iterations >= dynamicMax) {
            break;
          }
        }
      }
    }

    if (bestModel === undefined) {
      return {
        model: undefined,
        inliers: empty,
        inlierCount: 0,
        iterations,
        status: sawModel ? "breakdown" : "degenerate",
        residualSum: 0,
      };
    }
    const count = Math.max(0, bestCount);
    return {
      model: bestModel,
      inliers: bestInliers,
      inlierCount: count,
      iterations,
      status: count >= sampleSize ? "converged" : "degenerate",
      residualSum: bestResidualSum,
    };
  }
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
  const left = hartleyNormalizePoints(a, indices);
  const right = hartleyNormalizePoints(b, indices);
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
  const h = multiply3(
    multiply3(rightInverse, normalizedH),
    left.transform,
  );
  const result = canonicalizeModel(h);
  if (result.every((value) => value === 0)) {
    return undefined;
  }
  return result;
}

function symTransferResidualSquared(
  h: Float64Array,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const inverse = invert3(h);
  if (inverse === undefined) {
    return Number.POSITIVE_INFINITY;
  }
  const projected = multiplyMatVec3(h, ax, ay, 1);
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

function sampsonResidualSquared(
  f: Float64Array,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const fx0 =
    (f[0] as number) * ax + (f[1] as number) * ay + (f[2] as number);
  const fx1 =
    (f[3] as number) * ax + (f[4] as number) * ay + (f[5] as number);
  const fx2 =
    (f[6] as number) * ax + (f[7] as number) * ay + (f[8] as number);
  const fty0 =
    (f[0] as number) * bx + (f[3] as number) * by + (f[6] as number);
  const fty1 =
    (f[1] as number) * bx + (f[4] as number) * by + (f[7] as number);
  const error = bx * fx0 + by * fx1 + fx2;
  const denominator = fx0 * fx0 + fx1 * fx1 + fty0 * fty0 + fty1 * fty1;
  if (!(denominator > 1e-20)) {
    return Number.POSITIVE_INFINITY;
  }
  return (error * error) / denominator;
}

function fundamentalFromEightPoint(
  a: Float64Array,
  b: Float64Array,
  indices: ArrayLike<number>,
): Float64Array | undefined {
  if (indices.length < 8) {
    return undefined;
  }
  const left = hartleyNormalizePoints(a, indices);
  const right = hartleyNormalizePoints(b, indices);
  if (left === undefined || right === undefined) {
    return undefined;
  }
  const count = indices.length;
  const matrix = new Float64Array(count * 9);
  for (let position = 0; position < count; position++) {
    const x = left.normalized[position * 2] as number;
    const y = left.normalized[position * 2 + 1] as number;
    const u = right.normalized[position * 2] as number;
    const v = right.normalized[position * 2 + 1] as number;
    const base = position * 9;
    matrix[base] = u * x;
    matrix[base + 1] = u * y;
    matrix[base + 2] = u;
    matrix[base + 3] = v * x;
    matrix[base + 4] = v * y;
    matrix[base + 5] = v;
    matrix[base + 6] = x;
    matrix[base + 7] = y;
    matrix[base + 8] = 1;
  }
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(count, 9, matrix), {
      full: true,
    });
  } catch {
    return undefined;
  }
  const v = svd.v().toArray();
  const normalizedF = new Float64Array(9);
  for (let row = 0; row < 9; row++) {
    normalizedF[row] = v[row * 9 + 8] as number;
  }
  const rightTranspose = transpose3(right.transform);
  const f = multiply3(
    multiply3(rightTranspose, normalizedF),
    left.transform,
  );
  let fSvd: SVDFactorization;
  try {
    fSvd = new SVDFactorization(new DenseMatrix(3, 3, f), { full: true });
  } catch {
    return undefined;
  }
  const u = fSvd.u().toArray();
  const vv = fSvd.v().toArray();
  const s = fSvd.singularValues();
  const projected = new Float64Array(9);
  const kept = [s[0] as number, s[1] as number, 0];
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum +=
          (u[row * 3 + k] as number) *
          (kept[k] as number) *
          (vv[column * 3 + k] as number);
      }
      projected[row * 3 + column] = sum;
    }
  }
  const result = canonicalizeModel(projected);
  return result.every((value) => value === 0) ? undefined : result;
}

function essentialFromEightPoint(
  a: Float64Array,
  b: Float64Array,
  indices: ArrayLike<number>,
): Float64Array | undefined {
  if (indices.length < 8) {
    return undefined;
  }
  const left = hartleyNormalizePoints(a, indices);
  const right = hartleyNormalizePoints(b, indices);
  if (left === undefined || right === undefined) {
    return undefined;
  }
  const count = indices.length;
  const matrix = new Float64Array(count * 9);
  for (let position = 0; position < count; position++) {
    const x = left.normalized[position * 2] as number;
    const y = left.normalized[position * 2 + 1] as number;
    const u = right.normalized[position * 2] as number;
    const v = right.normalized[position * 2 + 1] as number;
    const base = position * 9;
    matrix[base] = u * x;
    matrix[base + 1] = u * y;
    matrix[base + 2] = u;
    matrix[base + 3] = v * x;
    matrix[base + 4] = v * y;
    matrix[base + 5] = v;
    matrix[base + 6] = x;
    matrix[base + 7] = y;
    matrix[base + 8] = 1;
  }
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(count, 9, matrix), {
      full: true,
    });
  } catch {
    return undefined;
  }
  const v = svd.v().toArray();
  const normalizedF = new Float64Array(9);
  for (let row = 0; row < 9; row++) {
    normalizedF[row] = v[row * 9 + 8] as number;
  }
  const raw = multiply3(
    multiply3(transpose3(right.transform), normalizedF),
    left.transform,
  );
  let eSvd: SVDFactorization;
  try {
    eSvd = new SVDFactorization(new DenseMatrix(3, 3, raw), {
      full: true,
    });
  } catch {
    return undefined;
  }
  const u = eSvd.u().toArray();
  const vv = eSvd.v().toArray();
  const projected = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 2; k++) {
        sum +=
          (u[row * 3 + k] as number) * (vv[column * 3 + k] as number);
      }
      projected[row * 3 + column] = sum;
    }
  }
  const result = canonicalizeModel(projected);
  return result.every((value) => value === 0) ? undefined : result;
}

class HomographyEstimator implements ModelEstimator<Float64Array> {
  readonly sampleSize = 4;
  readonly residualScale = 1;
  private readonly _a: Float64Array;
  private readonly _b: Float64Array;

  constructor(a: Float64Array, b: Float64Array) {
    this._a = a;
    this._b = b;
  }

  degenerate(sample: Int32Array): boolean {
    return isDegenerateSample(this._a, this._b, sample);
  }

  fit(sample: Int32Array): Float64Array[] {
    const model = fitHomographyNormalized(this._a, this._b, sample);
    return model === undefined ? [] : [model];
  }

  refit(inliers: Int32Array): Float64Array | undefined {
    return fitHomographyNormalized(this._a, this._b, inliers);
  }

  residual(model: Float64Array, match: number): number {
    return symTransferResidualSquared(
      model,
      this._a[match * 2] as number,
      this._a[match * 2 + 1] as number,
      this._b[match * 2] as number,
      this._b[match * 2 + 1] as number,
    );
  }
}

class FundamentalEstimator implements ModelEstimator<Float64Array> {
  readonly sampleSize = 7;
  readonly residualScale = 1;
  private readonly _a: Float64Array;
  private readonly _b: Float64Array;

  constructor(a: Float64Array, b: Float64Array) {
    this._a = a;
    this._b = b;
  }

  degenerate(sample: Int32Array): boolean {
    return isDegenerateSample(this._a, this._b, sample);
  }

  fit(sample: Int32Array): Float64Array[] {
    const result = sevenPointFundamental.solve(
      { a: this._a, b: this._b },
      sample,
    );
    return result.models.filter(
      (model) => model.length === 9 && checkMatrix(model),
    );
  }

  refit(inliers: Int32Array): Float64Array | undefined {
    return fundamentalFromEightPoint(this._a, this._b, inliers);
  }

  residual(model: Float64Array, match: number): number {
    return sampsonResidualSquared(
      model,
      this._a[match * 2] as number,
      this._a[match * 2 + 1] as number,
      this._b[match * 2] as number,
      this._b[match * 2 + 1] as number,
    );
  }
}

class EssentialEstimator implements ModelEstimator<Float64Array> {
  readonly sampleSize = 5;
  readonly residualScale: number;
  private readonly _a: Float64Array;
  private readonly _b: Float64Array;

  constructor(a: Float64Array, b: Float64Array, residualScale: number) {
    this._a = a;
    this._b = b;
    this.residualScale = residualScale;
  }

  degenerate(sample: Int32Array): boolean {
    return isDegenerateSample(this._a, this._b, sample);
  }

  fit(sample: Int32Array): Float64Array[] {
    const result = fivePointEssential.solve(
      { a: this._a, b: this._b },
      sample,
    );
    return result.models.filter(
      (model) => model.length === 9 && checkMatrix(model),
    );
  }

  refit(inliers: Int32Array): Float64Array | undefined {
    const candidates: Float64Array[] = [];
    const eight = essentialFromEightPoint(this._a, this._b, inliers);
    if (eight !== undefined) {
      candidates.push(eight);
    }
    const count = inliers.length;
    if (count >= 5) {
      let centerX = 0;
      let centerY = 0;
      for (let index = 0; index < count; index++) {
        const matchIndex = inliers[index] as number;
        centerX += this._a[matchIndex * 2] as number;
        centerY += this._a[matchIndex * 2 + 1] as number;
      }
      centerX /= count;
      centerY /= count;
      const selected: number[] = [];
      let firstIndex = inliers[0] as number;
      let bestDistance = -1;
      for (let index = 0; index < count; index++) {
        const matchIndex = inliers[index] as number;
        const dx = (this._a[matchIndex * 2] as number) - centerX;
        const dy = (this._a[matchIndex * 2 + 1] as number) - centerY;
        const distance = dx * dx + dy * dy;
        if (distance > bestDistance) {
          bestDistance = distance;
          firstIndex = matchIndex;
        }
      }
      selected.push(firstIndex);
      while (selected.length < 5) {
        let nextIndex = -1;
        let farthest = -1;
        for (let index = 0; index < count; index++) {
          const matchIndex = inliers[index] as number;
          if (selected.includes(matchIndex)) {
            continue;
          }
          let minimum = Number.POSITIVE_INFINITY;
          for (const chosen of selected) {
            const dx =
              (this._a[matchIndex * 2] as number) -
              (this._a[chosen * 2] as number);
            const dy =
              (this._a[matchIndex * 2 + 1] as number) -
              (this._a[chosen * 2 + 1] as number);
            const distance = dx * dx + dy * dy;
            if (distance < minimum) {
              minimum = distance;
            }
          }
          if (minimum > farthest) {
            farthest = minimum;
            nextIndex = matchIndex;
          }
        }
        if (nextIndex < 0) {
          break;
        }
        selected.push(nextIndex);
      }
      if (selected.length === 5) {
        try {
          const solved = fivePointEssential.solve(
            { a: this._a, b: this._b },
            Int32Array.from(selected),
          );
          for (const model of solved.models) {
            if (model.length === 9 && checkMatrix(model)) {
              candidates.push(model);
            }
          }
        } catch {
          // Ignore a numerical breakdown in the inner minimal solve.
        }
      }
    }
    if (candidates.length === 0) {
      return undefined;
    }
    let bestModel = candidates[0] as Float64Array;
    let bestResidual = Number.POSITIVE_INFINITY;
    for (const candidate of candidates) {
      let sum = 0;
      let valid = true;
      for (let index = 0; index < count; index++) {
        const matchIndex = inliers[index] as number;
        const residual = sampsonResidualSquared(
          candidate,
          this._a[matchIndex * 2] as number,
          this._a[matchIndex * 2 + 1] as number,
          this._b[matchIndex * 2] as number,
          this._b[matchIndex * 2 + 1] as number,
        );
        if (!Number.isFinite(residual)) {
          valid = false;
          break;
        }
        sum += residual;
      }
      if (valid && sum < bestResidual) {
        bestResidual = sum;
        bestModel = candidate;
      }
    }
    return bestModel;
  }

  residual(model: Float64Array, match: number): number {
    return sampsonResidualSquared(
      model,
      this._a[match * 2] as number,
      this._a[match * 2 + 1] as number,
      this._b[match * 2] as number,
      this._b[match * 2 + 1] as number,
    );
  }
}

function normalizeIntrinsics(
  value: unknown,
): { cameras: [PinholeCamera, PinholeCamera]; intrinsics: [CameraIntrinsics, CameraIntrinsics] } | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (!Array.isArray(value) || value.length !== 2) {
    throw new TypeError("intrinsics must be a pair of camera intrinsics");
  }
  const left = new PinholeCamera(value[0] as PinholeIntrinsics);
  const right = new PinholeCamera(value[1] as PinholeIntrinsics);
  const pair: [CameraIntrinsics, CameraIntrinsics] = [
    {
      fx: left.fx,
      fy: left.fy,
      cx: left.cx,
      cy: left.cy,
      skew: left.skew,
    },
    {
      fx: right.fx,
      fy: right.fy,
      cx: right.cx,
      cy: right.cy,
      skew: right.skew,
    },
  ];
  return { cameras: [left, right], intrinsics: pair };
}


function solveSmallLinearSystem(
  matrix: Float64Array,
  rhs: Float64Array,
  size: number,
): Float64Array | undefined {
  const a = new Float64Array(matrix);
  const b = new Float64Array(rhs);
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    let pivotMagnitude = Math.abs(a[column * size + column] as number);
    for (let row = column + 1; row < size; row++) {
      const magnitude = Math.abs(a[row * size + column] as number);
      if (magnitude > pivotMagnitude) {
        pivotMagnitude = magnitude;
        pivotRow = row;
      }
    }
    if (!(pivotMagnitude > 1e-15) || !Number.isFinite(pivotMagnitude)) {
      return undefined;
    }
    if (pivotRow !== column) {
      for (let k = 0; k < size; k++) {
        const temp = a[column * size + k] as number;
        a[column * size + k] = a[pivotRow * size + k] as number;
        a[pivotRow * size + k] = temp;
      }
      const tempRhs = b[column] as number;
      b[column] = b[pivotRow] as number;
      b[pivotRow] = tempRhs;
    }
    const pivot = a[column * size + column] as number;
    for (let row = column + 1; row < size; row++) {
      const factor = (a[row * size + column] as number) / pivot;
      if (factor === 0) {
        continue;
      }
      for (let k = column; k < size; k++) {
        a[row * size + k] =
          (a[row * size + k] as number) -
          factor * (a[column * size + k] as number);
      }
      b[row] = (b[row] as number) - factor * (b[column] as number);
    }
  }
  const result = new Float64Array(size);
  for (let row = size - 1; row >= 0; row--) {
    let sum = b[row] as number;
    for (let column = row + 1; column < size; column++) {
      sum -= (a[row * size + column] as number) * (result[column] as number);
    }
    const diagonal = a[row * size + row] as number;
    if (!(Math.abs(diagonal) > 1e-15)) {
      return undefined;
    }
    result[row] = sum / diagonal;
  }
  for (const value of result) {
    if (!Number.isFinite(value)) {
      return undefined;
    }
  }
  return result;
}

function orthonormalBasis(
  t: readonly [number, number, number],
): [
  [number, number, number],
  [number, number, number],
] {
  const candidates: Array<[number, number, number]> = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  let reference = candidates[0] as [number, number, number];
  let minimum = Math.abs(reference[0] * t[0] + reference[1] * t[1] + reference[2] * t[2]);
  for (const candidate of candidates) {
    const dot = Math.abs(
      candidate[0] * t[0] + candidate[1] * t[1] + candidate[2] * t[2],
    );
    if (dot < minimum) {
      minimum = dot;
      reference = candidate;
    }
  }
  const first = cross3(reference, t);
  const firstNorm = Math.hypot(first[0], first[1], first[2]);
  const e1: [number, number, number] = [
    first[0] / firstNorm,
    first[1] / firstNorm,
    first[2] / firstNorm,
  ];
  const second = cross3(t, e1);
  const secondNorm = Math.hypot(second[0], second[1], second[2]);
  const e2: [number, number, number] = [
    second[0] / secondNorm,
    second[1] / secondNorm,
    second[2] / secondNorm,
  ];
  return [e1, e2];
}

function cross3(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function refineEssentialModel(
  initial: Float64Array,
  coordsA: Float64Array,
  coordsB: Float64Array,
  inliers: ArrayLike<number>,
): Float64Array | undefined {
  if (inliers.length < 5) {
    return undefined;
  }
  const count = inliers.length;
  const ax = new Float64Array(count);
  const ay = new Float64Array(count);
  const bx = new Float64Array(count);
  const by = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    const matchIndex = inliers[index] as number;
    ax[index] = coordsA[matchIndex * 2] as number;
    ay[index] = coordsA[matchIndex * 2 + 1] as number;
    bx[index] = coordsB[matchIndex * 2] as number;
    by[index] = coordsB[matchIndex * 2 + 1] as number;
  }
  const residualFor = (
    r: Float64Array,
    t: readonly [number, number, number],
  ): { residuals: Float64Array; cost: number } => {
    const skew = skewMatrix(t[0], t[1], t[2]);
    const e = new Float64Array(9);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) {
          sum +=
            (skew[row * 3 + k] as number) *
            (r[k * 3 + column] as number);
        }
        e[row * 3 + column] = sum;
      }
    }
    const residuals = new Float64Array(count);
    let cost = 0;
    for (let index = 0; index < count; index++) {
      const fx0 =
        (e[0] as number) * (ax[index] as number) +
        (e[1] as number) * (ay[index] as number) +
        (e[2] as number);
      const fx1 =
        (e[3] as number) * (ax[index] as number) +
        (e[4] as number) * (ay[index] as number) +
        (e[5] as number);
      const fx2 =
        (e[6] as number) * (ax[index] as number) +
        (e[7] as number) * (ay[index] as number) +
        (e[8] as number);
      const fty0 =
        (e[0] as number) * (bx[index] as number) +
        (e[3] as number) * (by[index] as number) +
        (e[6] as number);
      const fty1 =
        (e[1] as number) * (bx[index] as number) +
        (e[4] as number) * (by[index] as number) +
        (e[7] as number);
      const e0 =
        (bx[index] as number) * fx0 +
        (by[index] as number) * fx1 +
        fx2;
      const denominator =
        fx0 * fx0 + fx1 * fx1 + fty0 * fty0 + fty1 * fty1;
      if (!(denominator > 1e-20)) {
        return {
          residuals: new Float64Array(count).fill(1e6),
          cost: Number.POSITIVE_INFINITY,
        };
      }
      const residual = e0 / Math.sqrt(denominator);
      residuals[index] = residual;
      cost += residual * residual;
    }
    return { residuals, cost };
  };
  const makeRotation = (
    omega: readonly [number, number, number],
  ): Float64Array<ArrayBufferLike> =>
    SO3.exp([omega[0], omega[1], omega[2]]).matrix();
  const applyUpdate = (
    r: Float64Array,
    t: readonly [number, number, number],
    basis: [[number, number, number], [number, number, number]],
    params: readonly number[],
  ): { r: Float64Array<ArrayBufferLike>; t: [number, number, number] } => {
    const omegaRotation = makeRotation([
      params[0] as number,
      params[1] as number,
      params[2] as number,
    ]);
    const newRotation = new Float64Array(9);
    for (let row = 0; row < 3; row++) {
      for (let column = 0; column < 3; column++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) {
          sum +=
            (omegaRotation[row * 3 + k] as number) *
            (r[k * 3 + column] as number);
        }
        newRotation[row * 3 + column] = sum;
      }
    }
    const u = params[3] as number;
    const v = params[4] as number;
    const newT: [number, number, number] = [
      t[0] + u * (basis[0][0] as number) + v * (basis[1][0] as number),
      t[1] + u * (basis[0][1] as number) + v * (basis[1][1] as number),
      t[2] + u * (basis[0][2] as number) + v * (basis[1][2] as number),
    ];
    const norm = Math.hypot(newT[0], newT[1], newT[2]);
    if (!(norm > 1e-12)) {
      return { r: newRotation, t: [t[0], t[1], t[2]] };
    }
    return {
      r: newRotation,
      t: [newT[0] / norm, newT[1] / norm, newT[2] / norm],
    };
  };
  const optimizeFrom = (
    startRotation: Float64Array<ArrayBufferLike>,
    startTranslation: [number, number, number],
  ): {
    r: Float64Array<ArrayBufferLike>;
    t: [number, number, number];
    cost: number;
  } | undefined => {
    let rotation = startRotation;
    let translation = startTranslation;
    let current = residualFor(rotation, translation);
    if (!Number.isFinite(current.cost)) {
      return undefined;
    }
    let lambda = 1e-4;
    const stepSize = 1e-6;
    const parameterCount = 5;
    for (let iteration = 0; iteration < 15; iteration++) {
      const basis = orthonormalBasis(translation);
      const jacobian = new Float64Array(count * parameterCount);
      for (let parameter = 0; parameter < parameterCount; parameter++) {
        const params = new Array<number>(parameterCount).fill(0);
        params[parameter] = stepSize;
        const updated = applyUpdate(rotation, translation, basis, params);
        const perturbed = residualFor(updated.r, updated.t);
        if (!Number.isFinite(perturbed.cost)) {
          continue;
        }
        for (let index = 0; index < count; index++) {
          jacobian[index * parameterCount + parameter] =
            ((perturbed.residuals[index] as number) -
              (current.residuals[index] as number)) /
            stepSize;
        }
      }
      const hessian = new Float64Array(parameterCount * parameterCount);
      const gradient = new Float64Array(parameterCount);
      for (let row = 0; row < count; row++) {
        for (let a = 0; a < parameterCount; a++) {
          const ja = jacobian[row * parameterCount + a] as number;
          gradient[a] =
            (gradient[a] as number) +
            ja * (current.residuals[row] as number);
          for (let b = 0; b < parameterCount; b++) {
            hessian[a * parameterCount + b] =
              (hessian[a * parameterCount + b] as number) +
              ja * (jacobian[row * parameterCount + b] as number);
          }
        }
      }
      let accepted = false;
      for (let attempt = 0; attempt < 5; attempt++) {
        const damped = new Float64Array(hessian);
        for (let index = 0; index < parameterCount; index++) {
          damped[index * parameterCount + index] =
            (damped[index * parameterCount + index] as number) + lambda;
        }
        const negativeGradient = new Float64Array(parameterCount);
        for (let index = 0; index < parameterCount; index++) {
          negativeGradient[index] = -(gradient[index] as number);
        }
        const delta = solveSmallLinearSystem(
          damped,
          negativeGradient,
          parameterCount,
        );
        if (delta === undefined) {
          lambda *= 10;
          continue;
        }
        let stepNorm = 0;
        for (const value of delta) {
          stepNorm += value * value;
        }
        if (stepNorm < 1e-18) {
          accepted = false;
          break;
        }
        const updated = applyUpdate(
          rotation,
          translation,
          basis,
          [delta[0], delta[1], delta[2], delta[3], delta[4]],
        );
        const candidate = residualFor(updated.r, updated.t);
        if (candidate.cost < current.cost) {
          rotation = updated.r;
          translation = updated.t;
          current = candidate;
          lambda = Math.max(1e-12, lambda / 3);
          accepted = true;
          break;
        }
        lambda *= 10;
      }
      if (!accepted) {
        break;
      }
      if (current.cost <= 1e-20) {
        break;
      }
    }
    return { r: rotation, t: translation, cost: current.cost };
  };
  const candidates = decomposeEssential(initial);
  let best:
    | {
        r: Float64Array<ArrayBufferLike>;
        t: [number, number, number];
        cost: number;
      }
    | undefined;
  for (const pose of candidates) {
    const projectionPose = pose.inverse();
    const translation: [number, number, number] = [
      projectionPose.translation[0],
      projectionPose.translation[1],
      projectionPose.translation[2],
    ];
    const norm = Math.hypot(translation[0], translation[1], translation[2]);
    if (!(norm > 1e-12)) {
      continue;
    }
    const rotation: Float64Array<ArrayBufferLike> = new Float64Array(
      projectionPose.rotation.matrix(),
    );
    const result = optimizeFrom(rotation, [
      translation[0] / norm,
      translation[1] / norm,
      translation[2] / norm,
    ]);
    if (
      result !== undefined &&
      (best === undefined || result.cost < best.cost)
    ) {
      best = result;
    }
  }
  if (best === undefined) {
    return undefined;
  }
  const skew = skewMatrix(best.t[0], best.t[1], best.t[2]);
  const refined = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum +=
          (skew[row * 3 + k] as number) *
          (best.r[k * 3 + column] as number);
      }
      refined[row * 3 + column] = sum;
    }
  }
  const canonical = canonicalizeModel(refined);
  return canonical.every((value) => value === 0) ? undefined : canonical;
}

function buildCoordinateArrays(
  matches: MatchSet,
  a: KeypointSet,
  b: KeypointSet,
  normalizeWith: [PinholeCamera, PinholeCamera] | undefined,
): { a: Float64Array; b: Float64Array } {
  const count = matches.size;
  const resultA = new Float64Array(count * 2);
  const resultB = new Float64Array(count * 2);
  const query = matches.queryIndex;
  const train = matches.trainIndex;
  for (let index = 0; index < count; index++) {
    const qa = query[index] as number;
    const tb = train[index] as number;
    if (qa < 0 || qa >= a.size) {
      throw new RangeError(`match ${index} query index is out of range`);
    }
    if (tb < 0 || tb >= b.size) {
      throw new RangeError(`match ${index} train index is out of range`);
    }
    const ka = a.get(qa);
    const kb = b.get(tb);
    if (normalizeWith === undefined) {
      resultA[index * 2] = ka.x;
      resultA[index * 2 + 1] = ka.y;
      resultB[index * 2] = kb.x;
      resultB[index * 2 + 1] = kb.y;
    } else {
      const na = normalizeWith[0].normalize(ka.x, ka.y);
      const nb = normalizeWith[1].normalize(kb.x, kb.y);
      resultA[index * 2] = na[0];
      resultA[index * 2 + 1] = na[1];
      resultB[index * 2] = nb[0];
      resultB[index * 2 + 1] = nb[1];
    }
  }
  return { a: resultA, b: resultB };
}

function createGeometryResult(params: {
  kind: GeometryModel;
  model: Float64Array;
  inliers: BitSet;
  inlierRatio: number;
  iterations: number;
  rms: number;
  status: GeometryStatus;
  pose?: SE3;
  matches?: MatchSet;
  keypointA?: KeypointSet;
  keypointB?: KeypointSet;
  intrinsics?: readonly [CameraIntrinsics, CameraIntrinsics];
  points?: Float64Array;
  refined?: boolean;
  bundleIterations?: number;
}): GeometryResult {
  const result: GeometryResult = {
    kind: params.kind,
    type: params.kind,
    modelKind: params.kind,
    model: params.model,
    matrix: params.model,
    inlierCount: params.inliers.size,
    H: params.kind === "homography" ? params.model : undefined,
    F: params.kind === "fundamental" ? params.model : undefined,
    E: params.kind === "essential" ? params.model : undefined,
    inliers: params.inliers,
    inlierRatio: params.inlierRatio,
    iterations: params.iterations,
    rms: params.rms,
    residualRms: params.rms,
    status: params.status,
    pose: params.pose,
    matches: params.matches,
    keypointA: params.keypointA,
    keypointB: params.keypointB,
    intrinsics: params.intrinsics,
    points: params.points,
    refined: params.refined,
    bundleIterations: params.bundleIterations,
  };
  return result;
}

function residualWithModel(
  kind: GeometryModel,
  model: Float64Array,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  if (kind === "homography") {
    return symTransferResidualSquared(model, ax, ay, bx, by);
  }
  return sampsonResidualSquared(model, ax, ay, bx, by);
}

export function geometryResidual(
  geometry: GeometryResult,
  matchIndex: number,
): number {
  if (geometry.matches === undefined || geometry.keypointA === undefined || geometry.keypointB === undefined) {
    throw new TypeError("geometry does not carry the matches needed for residuals");
  }
  const matches = geometry.matches;
  const ka = geometry.keypointA;
  const kb = geometry.keypointB;
  const qa = matches.queryIndex[matchIndex] as number;
  const tb = matches.trainIndex[matchIndex] as number;
  if (qa < 0 || qa >= ka.size || tb < 0 || tb >= kb.size) {
    throw new RangeError("match index is out of range");
  }
  const a = ka.get(qa);
  const b = kb.get(tb);
  if (geometry.kind === "essential") {
    if (geometry.intrinsics !== undefined) {
      const left = new PinholeCamera(geometry.intrinsics[0] as PinholeIntrinsics);
      const right = new PinholeCamera(geometry.intrinsics[1] as PinholeIntrinsics);
      const na = left.normalize(a.x, a.y);
      const nb = right.normalize(b.x, b.y);
      return sampsonResidualSquared(
        geometry.model,
        na[0],
        na[1],
        nb[0],
        nb[1],
      );
    }
    return sampsonResidualSquared(geometry.model, a.x, a.y, b.x, b.y);
  }
  return residualWithModel(geometry.kind, geometry.model, a.x, a.y, b.x, b.y);
}

/**
 * Robustly estimates a homography, fundamental matrix, or essential matrix
 * from matched keypoints with RANSAC/PROSAC and LO-RANSAC refitting.
 */
export function estimateGeometry(
  matches: MatchSet,
  a: KeypointSet,
  b: KeypointSet,
  options: GeometryOptions,
): GeometryResult {
  if (!(matches instanceof MatchSet)) {
    throw new TypeError("matches must be a MatchSet");
  }
  if (!(a instanceof KeypointSet)) {
    throw new TypeError("a must be a KeypointSet");
  }
  if (!(b instanceof KeypointSet)) {
    throw new TypeError("b must be a KeypointSet");
  }
  if (matches.validate() !== true) {
    throw new TypeError("matches is malformed");
  }
  const input = assertOptionsObject(options);
  const modelKind = input.model;
  if (
    modelKind !== "homography" &&
    modelKind !== "fundamental" &&
    modelKind !== "essential"
  ) {
    throw new TypeError("model must be 'homography', 'fundamental', or 'essential'");
  }
  const resolvedIntrinsics = normalizeIntrinsics(input.intrinsics);
  const intrinsics = resolvedIntrinsics?.intrinsics;
  const cameras = resolvedIntrinsics?.cameras;
  if (modelKind === "essential" && input.intrinsics === undefined) {
    // Essential estimation can run on already-normalized keypoints.
  }
  const threshold =
    input.threshold === undefined
      ? modelKind === "homography"
        ? 3
        : 1.5
      : assertFiniteNumber(input.threshold, "threshold");
  if (threshold < 0) {
    throw new RangeError("threshold must be non-negative");
  }
  const sampler = input.sampler === undefined ? "prosac" : input.sampler;
  if (sampler !== "ransac" && sampler !== "prosac") {
    throw new TypeError("sampler must be 'ransac' or 'prosac'");
  }
  const confidence =
    input.confidence === undefined
      ? 0.999
      : assertFiniteNumber(input.confidence, "confidence");
  if (!(confidence > 0 && confidence < 1)) {
    throw new RangeError("confidence must be in (0, 1)");
  }
  const maxIterations =
    input.maxIterations === undefined
      ? 10000
      : assertPositiveInteger(input.maxIterations, "maxIterations");
  const localOptimization =
    input.localOptimization === undefined
      ? true
      : input.localOptimization;
  if (typeof localOptimization !== "boolean") {
    throw new TypeError("localOptimization must be a boolean");
  }
  const seed =
    input.seed === undefined ? 0 : assertInteger(input.seed, "seed");

  const useNormalized = modelKind === "essential" && cameras !== undefined;
  const coords = buildCoordinateArrays(
    matches,
    a,
    b,
    useNormalized ? cameras : undefined,
  );
  let residualScale = 1;
  let ransacThreshold = threshold;
  if (modelKind === "essential" && cameras !== undefined) {
    const left = cameras[0];
    const right = cameras[1];
    residualScale = Math.sqrt(
      left.fx * left.fy * right.fx * right.fy,
    ) ** 0.5;
    if (!Number.isFinite(residualScale) || residualScale <= 0) {
      residualScale = 1;
    }
    ransacThreshold = threshold / residualScale;
  }
  let estimator: ModelEstimator<Float64Array>;
  if (modelKind === "homography") {
    estimator = new HomographyEstimator(coords.a, coords.b);
  } else if (modelKind === "fundamental") {
    estimator = new FundamentalEstimator(coords.a, coords.b);
  } else {
    estimator = new EssentialEstimator(coords.a, coords.b, residualScale);
  }
  const ransac = new Ransac<Float64Array>(estimator, {
    sampler,
    threshold: ransacThreshold,
    confidence,
    maxIterations,
    localOptimization,
    seed,
  });
  const outcome = ransac.run(matches);
  if (outcome.model === undefined) {
    return createGeometryResult({
      kind: modelKind,
      model: new Float64Array(9),
      inliers: outcome.inliers,
      inlierRatio: 0,
      iterations: outcome.iterations,
      rms: 0,
      status: outcome.status,
      matches,
      keypointA: a,
      keypointB: b,
      intrinsics,
    });
  }
  let model = outcome.model;
  let inliers = outcome.inliers;
  let inlierCount = outcome.inlierCount;
  let residualSum = 0;
  for (const index of inliers) {
    residualSum += estimator.residual(model, index);
  }
  if (modelKind === "essential" && inlierCount >= 5) {
    const refinedModel = refineEssentialModel(
      model,
      coords.a,
      coords.b,
      inliers.toArray(),
    );
    if (refinedModel !== undefined) {
      const refinedInliers = new BitSet(matches.size);
      let refinedCount = 0;
      let refinedSum = 0;
      for (let index = 0; index < matches.size; index++) {
        const residual = estimator.residual(refinedModel, index);
        if (
          Number.isFinite(residual) &&
          residual >= 0 &&
          residual <= ransacThreshold * ransacThreshold
        ) {
          refinedInliers.add(index);
          refinedCount++;
          refinedSum += residual;
        }
      }
      if (
        refinedCount > inlierCount ||
        (refinedCount === inlierCount && refinedSum < residualSum)
      ) {
        model = refinedModel;
        inliers = refinedInliers;
        inlierCount = refinedCount;
        residualSum = refinedSum;
      }
    }
  }
  const rms =
    inlierCount > 0
      ? Math.sqrt(residualSum / inlierCount) * residualScale
      : 0;
  let pose: SE3 | undefined;
  let points: Float64Array | undefined;
  if (modelKind === "essential" && inlierCount > 0) {
    const inlierIndices = inliers.toArray();
    const selection = selectPoseByCheirality(
      model,
      { a: coords.a, b: coords.b },
      inlierIndices,
    );
    pose = selection.pose;
    const triangulated = triangulate(
      pose,
      { a: coords.a, b: coords.b },
      inlierIndices,
    );
    points = triangulated.points;
  }
  return createGeometryResult({
    kind: modelKind,
    model,
    inliers,
    inlierRatio: inlierCount / matches.size,
    iterations: outcome.iterations,
    rms,
    status: outcome.status,
    pose,
    matches,
    keypointA: a,
    keypointB: b,
    intrinsics,
    points,
  });
}

function huberCost(residualSquared: number, delta: number): number {
  if (!(residualSquared >= 0) || !Number.isFinite(residualSquared)) {
    return Number.POSITIVE_INFINITY;
  }
  const norm = Math.sqrt(residualSquared);
  if (norm <= delta) {
    return 0.5 * residualSquared;
  }
  return delta * norm - 0.5 * delta * delta;
}

function huberWeight(residualSquared: number, delta: number): number {
  const norm = Math.sqrt(residualSquared);
  if (norm <= delta || norm === 0) {
    return 1;
  }
  return delta / norm;
}

function projectPoint(
  point: readonly [number, number, number],
): [number, number] | undefined {
  if (point[2] <= 1e-12) {
    return undefined;
  }
  return [point[0] / point[2], point[1] / point[2]];
}

function skewMatrix(x: number, y: number, z: number): Float64Array {
  return new Float64Array([0, -z, y, z, 0, -x, -y, x, 0]);
}

function essentialFromPose(pose: SE3): Float64Array {
  const inverse = pose.inverse();
  const rotation = inverse.rotation.matrix();
  const translation = inverse.translation;
  const skew = skewMatrix(
    translation[0],
    translation[1],
    translation[2],
  );
  const e = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum +=
          (skew[row * 3 + k] as number) *
          (rotation[k * 3 + column] as number);
      }
      e[row * 3 + column] = sum;
    }
  }
  return canonicalizeModel(e);
}

interface BundleObservation {
  originalIndex: number;
  ax: number;
  ay: number;
  bx: number;
  by: number;
  pointIndex: number;
}

/**
 * Levenberg–Marquardt two-view bundle adjustment over the right-camera pose
 * and the triangulated inlier points, using Part 41 `BlockSparseMatrix` and
 * `SchurComplementSolver` normal equations with Huber robust weighting.
 */
export function bundleAdjustTwoView(
  geometry: GeometryResult,
  a: KeypointSet,
  b: KeypointSet,
  options: BundleAdjustOptions = {},
): GeometryResult {
  if (
    geometry === null ||
    typeof geometry !== "object" ||
    geometry.kind !== "essential"
  ) {
    throw new RangeError(
      "bundleAdjustTwoView requires an essential-matrix geometry result",
    );
  }
  if (!(a instanceof KeypointSet)) {
    throw new TypeError("a must be a KeypointSet");
  }
  if (!(b instanceof KeypointSet)) {
    throw new TypeError("b must be a KeypointSet");
  }
  if (geometry.pose === undefined) {
    throw new RangeError("geometry has no pose to refine");
  }
  const input = assertOptionsObject(options);
  const iterations =
    input.iterations === undefined
      ? 20
      : assertPositiveInteger(input.iterations, "iterations");
  const huber =
    input.huber === undefined
      ? 1
      : assertFiniteNumber(input.huber, "huber");
  if (huber <= 0) {
    throw new RangeError("huber must be positive");
  }
  const matches = geometry.matches;
  if (matches === undefined) {
    throw new TypeError("geometry must carry its MatchSet for refinement");
  }
  const inlierIndices = geometry.inliers.toArray();
  if (inlierIndices.length < 5) {
    return {
      ...geometry,
      refined: true,
      bundleIterations: 0,
    };
  }
  const leftCamera =
    geometry.intrinsics === undefined
      ? undefined
      : new PinholeCamera(geometry.intrinsics[0] as PinholeIntrinsics);
  const rightCamera =
    geometry.intrinsics === undefined
      ? undefined
      : new PinholeCamera(geometry.intrinsics[1] as PinholeIntrinsics);
  const residualScale =
    leftCamera !== undefined && rightCamera !== undefined
      ? Math.sqrt(leftCamera.fx * leftCamera.fy * rightCamera.fx * rightCamera.fy) ** 0.5
      : 1;
  const delta = huber / Math.max(1e-12, residualScale);

  const count = inlierIndices.length;
  const normA = new Float64Array(count * 2);
  const normB = new Float64Array(count * 2);
  for (let index = 0; index < count; index++) {
    const matchIndex = inlierIndices[index] as number;
    const qa = matches.queryIndex[matchIndex] as number;
    const tb = matches.trainIndex[matchIndex] as number;
    if (qa < 0 || qa >= a.size || tb < 0 || tb >= b.size) {
      throw new RangeError("inlier match references a missing keypoint");
    }
    const ka = a.get(qa);
    const kb = b.get(tb);
    if (leftCamera !== undefined && rightCamera !== undefined) {
      const na = leftCamera.normalize(ka.x, ka.y);
      const nb = rightCamera.normalize(kb.x, kb.y);
      normA[index * 2] = na[0];
      normA[index * 2 + 1] = na[1];
      normB[index * 2] = nb[0];
      normB[index * 2 + 1] = nb[1];
    } else {
      normA[index * 2] = ka.x;
      normA[index * 2 + 1] = ka.y;
      normB[index * 2] = kb.x;
      normB[index * 2 + 1] = kb.y;
    }
  }
  let pose = geometry.pose;
  {
    const translation = pose.translation;
    const translationNorm = Math.hypot(
      translation[0],
      translation[1],
      translation[2],
    );
    if (translationNorm > 1e-12 && Math.abs(translationNorm - 1) > 1e-12) {
      pose = new SE3(pose.rotation, [
        translation[0] / translationNorm,
        translation[1] / translationNorm,
        translation[2] / translationNorm,
      ]);
    }
  }
  const triangulated = triangulate(pose, {
    a: normA,
    b: normB,
  });
  const sourcePoints = triangulated.points;
  const observations: BundleObservation[] = [];
  const pointsList: number[] = [];
  for (let index = 0; index < count; index++) {
    const x = sourcePoints[index * 3] as number;
    const y = sourcePoints[index * 3 + 1] as number;
    const z = sourcePoints[index * 3 + 2] as number;
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z) ||
      z <= 1e-9
    ) {
      continue;
    }
    const pointIndex = pointsList.length / 3;
    pointsList.push(x, y, z);
    observations.push({
      originalIndex: inlierIndices[index] as number,
      ax: normA[index * 2] as number,
      ay: normA[index * 2 + 1] as number,
      bx: normB[index * 2] as number,
      by: normB[index * 2 + 1] as number,
      pointIndex,
    });
  }
  const pointCount = pointsList.length / 3;
  if (observations.length < 5 || pointCount === 0) {
    return {
      ...geometry,
      refined: true,
      bundleIterations: 0,
    };
  }
  let points = new Float64Array(pointsList);
  let lambda = 1e-3;
  let accepted = 0;

  const evaluate = (
    candidatePose: SE3,
    candidatePoints: Float64Array,
    buildJacobian: boolean,
  ): {
    cost: number;
    rms: number;
    hessian?: BlockSparseMatrix;
    rhs?: Float64Array;
  } => {
    const rotation = candidatePose.rotation.matrix();
    const translation = candidatePose.translation;
    const rotationTranspose = transpose3(rotation);
    const observationCount = observations.length;
    const residual = new Float64Array(observationCount * 4);
    const rowBlockSizes = new Array<number>(observationCount).fill(4);
    const columnBlockSizes = new Array<number>(1 + pointCount);
    columnBlockSizes[0] = 6;
    for (let index = 0; index < pointCount; index++) {
      columnBlockSizes[index + 1] = 3;
    }
    const jacobian = buildJacobian
      ? new BlockSparseMatrix(rowBlockSizes, columnBlockSizes)
      : undefined;
    let cost = 0;
    let sumSquared = 0;
    for (let obsIndex = 0; obsIndex < observationCount; obsIndex++) {
      const obs = observations[obsIndex] as BundleObservation;
      const base = obs.pointIndex * 3;
      const x = candidatePoints[base] as number;
      const y = candidatePoints[base + 1] as number;
      const z = candidatePoints[base + 2] as number;
      const proj1 = projectPoint([x, y, z]);
      if (proj1 === undefined) {
        return { cost: Number.POSITIVE_INFINITY, rms: Number.POSITIVE_INFINITY };
      }
      const dx = x - (translation[0] as number);
      const dy = y - (translation[1] as number);
      const dz = z - (translation[2] as number);
      const x2 =
        (rotationTranspose[0] as number) * dx +
        (rotationTranspose[1] as number) * dy +
        (rotationTranspose[2] as number) * dz;
      const y2 =
        (rotationTranspose[3] as number) * dx +
        (rotationTranspose[4] as number) * dy +
        (rotationTranspose[5] as number) * dz;
      const z2 =
        (rotationTranspose[6] as number) * dx +
        (rotationTranspose[7] as number) * dy +
        (rotationTranspose[8] as number) * dz;
      const proj2 = projectPoint([x2, y2, z2]);
      if (proj2 === undefined) {
        return { cost: Number.POSITIVE_INFINITY, rms: Number.POSITIVE_INFINITY };
      }
      const r0 = proj1[0] - obs.ax;
      const r1 = proj1[1] - obs.ay;
      const r2 = proj2[0] - obs.bx;
      const r3 = proj2[1] - obs.by;
      const norm1Squared = r0 * r0 + r1 * r1;
      const norm2Squared = r2 * r2 + r3 * r3;
      cost += huberCost(norm1Squared, delta) + huberCost(norm2Squared, delta);
      sumSquared += norm1Squared + norm2Squared;
      if (jacobian === undefined) {
        continue;
      }
      const w1 = Math.sqrt(huberWeight(norm1Squared, delta));
      const w2 = Math.sqrt(huberWeight(norm2Squared, delta));
      residual[obsIndex * 4] = r0 * w1;
      residual[obsIndex * 4 + 1] = r1 * w1;
      residual[obsIndex * 4 + 2] = r2 * w2;
      residual[obsIndex * 4 + 3] = r3 * w2;

      const zInv = 1 / z;
      const zInv2 = zInv * zInv;
      const j1 = [
        zInv,
        0,
        -x * zInv2,
        0,
        zInv,
        -y * zInv2,
      ];
      const z2Inv = 1 / z2;
      const z2Inv2 = z2Inv * z2Inv;
      const jp2 = [
        z2Inv,
        0,
        -x2 * z2Inv2,
        0,
        z2Inv,
        -y2 * z2Inv2,
      ];
      const skewX = skewMatrix(x, y, z);
      const pose3x6 = new Float64Array(18);
      for (let row = 0; row < 3; row++) {
        for (let column = 0; column < 3; column++) {
          const value = -(rotationTranspose[row * 3 + column] as number);
          pose3x6[row * 6 + column] = value;
          let sum = 0;
          for (let k = 0; k < 3; k++) {
            sum +=
              (rotationTranspose[row * 3 + k] as number) *
              (skewX[k * 3 + column] as number);
          }
          pose3x6[row * 6 + 3 + column] = sum;
        }
      }
      const poseBlock = new Float64Array(4 * 6);
      const pointBlock = new Float64Array(4 * 3);
      for (let row = 0; row < 2; row++) {
        for (let column = 0; column < 3; column++) {
          pointBlock[row * 3 + column] = w1 * (j1[row * 3 + column] as number);
        }
        for (let column = 0; column < 6; column++) {
          let sum = 0;
          for (let k = 0; k < 3; k++) {
            sum +=
              (jp2[row * 3 + k] as number) *
              (pose3x6[k * 6 + column] as number);
          }
          poseBlock[(row + 2) * 6 + column] = w2 * sum;
        }
        for (let column = 0; column < 3; column++) {
          let sum = 0;
          for (let k = 0; k < 3; k++) {
            sum +=
              (jp2[row * 3 + k] as number) *
              (rotationTranspose[k * 3 + column] as number);
          }
          pointBlock[(row + 2) * 3 + column] = w2 * sum;
        }
      }
      jacobian.addBlock(obsIndex, 0, poseBlock);
      jacobian.addBlock(obsIndex, obs.pointIndex + 1, pointBlock);
    }
    let hessian: BlockSparseMatrix | undefined;
    let rhs: Float64Array | undefined;
    if (jacobian !== undefined) {
      hessian = jacobian.normalEquations();
      const gradient = jacobian.transposeMatvec(residual);
      rhs = new Float64Array(gradient.length);
      for (let index = 0; index < gradient.length; index++) {
        rhs[index] = -(gradient[index] as number);
      }
    }
    const rms =
      residualScale * Math.sqrt(sumSquared / (2 * observationCount));
    return { cost, rms, hessian, rhs };
  };

  let current = evaluate(pose, points, true);
  if (!Number.isFinite(current.cost) || current.hessian === undefined || current.rhs === undefined) {
    return {
      ...geometry,
      refined: true,
      bundleIterations: 0,
    };
  }
  for (let iteration = 0; iteration < iterations; iteration++) {
    let stepAccepted = false;
    for (let attempt = 0; attempt < 6; attempt++) {
      const solver = new SchurComplementSolver({ eliminatedFrom: 1 });
      const solved = solver.solve(
        current.hessian as BlockSparseMatrix,
        current.rhs as Float64Array,
        {
          damping: lambda,
          dampingMode: "additive",
        },
      );
      if (solved.status !== "converged") {
        lambda *= 10;
        continue;
      }
      const step = solved.step;
      let valid = true;
      for (const value of step) {
        if (!Number.isFinite(value)) {
          valid = false;
          break;
        }
      }
      if (!valid) {
        lambda *= 10;
        continue;
      }
      let candidatePose = SE3.exp([
        step[0] as number,
        step[1] as number,
        step[2] as number,
        step[3] as number,
        step[4] as number,
        step[5] as number,
      ]).compose(pose);
      const candidatePoints = new Float64Array(points);
      for (let index = 0; index < pointCount; index++) {
        candidatePoints[index * 3] =
          (candidatePoints[index * 3] as number) + (step[6 + index * 3] as number);
        candidatePoints[index * 3 + 1] =
          (candidatePoints[index * 3 + 1] as number) + (step[7 + index * 3] as number);
        candidatePoints[index * 3 + 2] =
          (candidatePoints[index * 3 + 2] as number) + (step[8 + index * 3] as number);
      }
      {
        const translation = candidatePose.translation;
        const translationNorm = Math.hypot(
          translation[0],
          translation[1],
          translation[2],
        );
        if (translationNorm > 1e-12 && Math.abs(translationNorm - 1) > 1e-12) {
          const scale = 1 / translationNorm;
          candidatePose = new SE3(candidatePose.rotation, [
            translation[0] * scale,
            translation[1] * scale,
            translation[2] * scale,
          ]);
          for (let index = 0; index < candidatePoints.length; index++) {
            candidatePoints[index] =
              (candidatePoints[index] as number) * scale;
          }
        }
      }
      const candidate = evaluate(candidatePose, candidatePoints, false);
      if (
        Number.isFinite(candidate.cost) &&
        candidate.cost < current.cost
      ) {
        pose = candidatePose;
        points = candidatePoints;
        current = evaluate(pose, points, true);
        accepted++;
        lambda = Math.max(1e-12, lambda / 3);
        stepAccepted = true;
        break;
      }
      lambda *= 10;
    }
    if (!stepAccepted) {
      break;
    }
    if (current.cost <= 1e-18) {
      break;
    }
  }
  if (accepted === 0) {
    return {
      ...geometry,
      refined: true,
      bundleIterations: 0,
    };
  }
  let newModel = essentialFromPose(pose);
  let dot = 0;
  for (let index = 0; index < 9; index++) {
    dot +=
      (newModel[index] as number) * (geometry.model[index] as number);
  }
  if (dot < 0) {
    for (let index = 0; index < 9; index++) {
      newModel[index] = -(newModel[index] as number);
    }
  }
  return createGeometryResult({
    kind: "essential",
    model: newModel,
    inliers: geometry.inliers,
    inlierRatio: geometry.inlierRatio,
    iterations: geometry.iterations,
    rms: current.rms,
    status: geometry.status,
    pose,
    matches: geometry.matches,
    keypointA: geometry.keypointA ?? a,
    keypointB: geometry.keypointB ?? b,
    intrinsics: geometry.intrinsics,
    points,
    refined: true,
    bundleIterations: accepted,
  });
}

export function serializeGeometryResult(geometry: GeometryResult): Record<string, unknown> {
  const record: Record<string, unknown> = {
    kind: geometry.kind,
    model: Array.from(geometry.model),
    inliers: Array.from(geometry.inliers),
    inlierRatio: geometry.inlierRatio,
    iterations: geometry.iterations,
    rms: geometry.rms,
    status: geometry.status,
    refined: geometry.refined ?? false,
    bundleIterations: geometry.bundleIterations ?? 0,
  };
  if (geometry.pose !== undefined) {
    record.pose = JSON.parse(geometry.pose.serialize()) as unknown;
  }
  if (geometry.matches !== undefined) {
    record.matches = JSON.parse(geometry.matches.serialize()) as unknown;
  }
  if (geometry.keypointA !== undefined) {
    record.keypointA = JSON.parse(geometry.keypointA.serialize()) as unknown;
  }
  if (geometry.keypointB !== undefined) {
    record.keypointB = JSON.parse(geometry.keypointB.serialize()) as unknown;
  }
  if (geometry.intrinsics !== undefined) {
    record.intrinsics = geometry.intrinsics.map((value) => ({ ...value }));
  }
  if (geometry.points !== undefined) {
    record.points = Array.from(geometry.points);
  }
  return record;
}

export function deserializeGeometryResult(json: unknown): GeometryResult {
  const record = readObject(json, "geometry");
  const kind = readString(record, "kind");
  if (kind !== "homography" && kind !== "fundamental" && kind !== "essential") {
    throw new TypeError("geometry kind is invalid");
  }
  const rawModel = readRawArray(record, "model");
  if (rawModel.length !== 9) {
    throw new TypeError("geometry model must have length 9");
  }
  const model = new Float64Array(9);
  for (let index = 0; index < 9; index++) {
    model[index] = readNumberValue(rawModel[index], `model[${index}]`);
  }
  const rawInliers = readRawArray(record, "inliers");
  const inliers = new BitSet(
    typeof record.matches === "object" && record.matches !== null
      ? (() => {
          const matchRecord = record.matches as { queryIndex?: unknown };
          return Array.isArray(matchRecord.queryIndex) ? matchRecord.queryIndex.length : rawInliers.length;
        })()
      : rawInliers.length,
  );
  for (let index = 0; index < rawInliers.length; index++) {
    const value = readInteger({ value: rawInliers[index] }, "value");
    if (value < 0 || value >= inliers.universe) {
      throw new TypeError("inlier index is out of range");
    }
    inliers.add(value);
  }
  let pose: SE3 | undefined;
  if (record.pose !== undefined) {
    pose = SE3.deserialize(record.pose);
  }
  const matches =
    record.matches === undefined
      ? undefined
      : MatchSet.deserialize(record.matches);
  const keypointA =
    record.keypointA === undefined
      ? undefined
      : KeypointSet.deserialize(record.keypointA);
  const keypointB =
    record.keypointB === undefined
      ? undefined
      : KeypointSet.deserialize(record.keypointB);
  let intrinsics: [CameraIntrinsics, CameraIntrinsics] | undefined;
  if (record.intrinsics !== undefined) {
    const raw = readArray(record, "intrinsics");
    if (raw.length !== 2) {
      throw new TypeError("intrinsics must have length 2");
    }
    const left = readObject(raw[0], "intrinsics[0]");
    const right = readObject(raw[1], "intrinsics[1]");
    intrinsics = [
      {
        fx: readNumberValue(left.fx, "fx"),
        fy: readNumberValue(left.fy, "fy"),
        cx: readNumberValue(left.cx, "cx"),
        cy: readNumberValue(left.cy, "cy"),
        skew: left.skew === undefined ? 0 : readNumberValue(left.skew, "skew"),
      },
      {
        fx: readNumberValue(right.fx, "fx"),
        fy: readNumberValue(right.fy, "fy"),
        cx: readNumberValue(right.cx, "cx"),
        cy: readNumberValue(right.cy, "cy"),
        skew: right.skew === undefined ? 0 : readNumberValue(right.skew, "skew"),
      },
    ];
  }
  let points: Float64Array | undefined;
  if (record.points !== undefined) {
    const raw = readArray(record, "points");
    points = new Float64Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      points[index] = readNumberValue(raw[index], `points[${index}]`);
    }
  }
  return createGeometryResult({
    kind,
    model,
    inliers,
    inlierRatio: readNumberValue(record.inlierRatio, "inlierRatio"),
    iterations: readInteger(record, "iterations"),
    rms: readNumberValue(record.rms, "rms"),
    status: readString(record, "status") as GeometryStatus,
    pose,
    matches,
    keypointA,
    keypointB,
    intrinsics,
    points,
    refined: record.refined === true,
    bundleIterations:
      typeof record.bundleIterations === "number"
        ? record.bundleIterations
        : undefined,
  });
}

