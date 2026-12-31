import { DenseMatrix } from "../numeric/dense.ts";
import { CholeskyFactorization } from "../numeric/cholesky.ts";
import { SVDFactorization } from "../numeric/svd.ts";
import { KdTree } from "../spatial/kd-tree.ts";
import { Raster } from "../vision/raster.ts";
import { SE3 } from "../vision/se3.ts";
import { SO3, type Vec3 } from "../vision/so3.ts";
import type { SolverStatus } from "./mesh.ts";
import { PinholeCamera } from "./pinhole-camera.ts";
import { PointCloud } from "./point-cloud.ts";
import {
  assertBoolean,
  assertFiniteNumber,
  assertNonNegativeNumber,
  assertPositiveInteger,
  assertPositiveNumber,
  assertVoxelOptions,
  readVec3,
} from "./voxel-channel.ts";

export interface RegistrationTargetOptions {
  estimateNormals?: { k?: number };
  leafSize?: number;
}

export interface IcpRobustKernel {
  kernel: "huber" | "tukey" | "cauchy";
  scale: number;
}

export type IcpMethod = "point-to-point" | "point-to-plane";

export interface IcpStage {
  voxelSize: number;
  maxCorrespondenceDistance?: number;
  maxIterations?: number;
}

export interface IcpOptions {
  method?: IcpMethod;
  initial?: SE3;
  maxIterations?: number;
  maxCorrespondenceDistance?: number;
  maxNormalAngle?: number;
  trim?: number;
  robust?: IcpRobustKernel;
  reciprocal?: boolean;
  translationTolerance?: number;
  rotationTolerance?: number;
  schedule?: readonly IcpStage[];
}

export interface IcpResult {
  readonly pose: SE3;
  readonly status: SolverStatus;
  readonly iterations: number;
  readonly correspondences: number;
  readonly rmse: number;
  readonly fitness: number;
  readonly information?: Float64Array;
}

export interface AlignPointsOptions {
  weights?: ArrayLike<number>;
  scale?: boolean;
}

export interface AlignPointsResult {
  pose: SE3;
  scale: number;
  status: SolverStatus;
}

export interface ProjectiveIcpOptions {
  initial?: SE3;
  levels?: number;
  iterations?: readonly number[];
  maxDistance?: number;
  maxNormalAngle?: number;
  robust?: IcpRobustKernel;
}

export interface ProjectiveIcpFrame {
  depth: Raster;
  camera: PinholeCamera;
}

export interface ProjectiveIcpModel {
  depth: Raster;
  normals: Raster;
  camera: PinholeCamera;
  pose: SE3;
}

const DEFAULT_MAX_ITERATIONS = 30;
const DEFAULT_TRIM = 1;
const DEFAULT_ROTATION_TOLERANCE = 1e-6;
const DEFAULT_TRANSLATION_TOLERANCE_FACTOR = 1e-6;
const DEFAULT_LEVELS = 3;
const DEFAULT_LEVEL_ITERATIONS = [10, 5, 4] as const;
const NORMAL_EPSILON = 1e-6;
const RANK_EPSILON = 1e-12;
const PLANE_CONDITION_EPSILON = 1e-12;

interface ResolvedStage {
  voxelSize: number;
  maxCorrespondenceDistance: number;
  maxIterations: number;
}

interface ResolvedIcpOptions {
  method: IcpMethod;
  initial: SE3;
  maxIterations: number;
  maxCorrespondenceDistance: number;
  maxNormalAngle: number;
  trim: number;
  robust: IcpRobustKernel | undefined;
  reciprocal: boolean;
  translationTolerance: number | undefined;
  rotationTolerance: number;
  schedule: ResolvedStage[] | undefined;
}

interface Correspondence {
  order: number;
  targetIndex: number;
  sx: number;
  sy: number;
  sz: number;
  qx: number;
  qy: number;
  qz: number;
  nx: number;
  ny: number;
  nz: number;
  distance: number;
  weight: number;
}

interface UmeyamaResult {
  rotation: Float64Array;
  translation: [number, number, number];
  scale: number;
  status: SolverStatus;
}

interface PlaneSystemResult {
  status: "ok" | "degenerate" | "breakdown";
  delta?: [number, number, number, number, number, number];
  information: Float64Array;
}

function assertArrayLikeNumbers(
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
  const array = value as ArrayLike<number>;
  const length = array.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  for (let index = 0; index < length; index++) {
    assertFiniteNumber(array[index], `${name}[${index}]`);
  }
  return array;
}

function readPointArray(
  value: unknown,
  name: string,
): { points: Float64Array; count: number } {
  const array = assertArrayLikeNumbers(value, name);
  if (array.length % 3 !== 0) {
    throw new RangeError(`${name} length must be a multiple of 3`);
  }
  const points = new Float64Array(array.length);
  for (let index = 0; index < array.length; index++) {
    points[index] = array[index] as number;
  }
  return { points, count: array.length / 3 };
}

function readWeights(
  value: unknown,
  count: number,
): Float64Array | undefined {
  if (value === undefined) {
    return undefined;
  }
  const array = assertArrayLikeNumbers(value, "weights");
  if (array.length !== count) {
    throw new RangeError("weights length must match the number of points");
  }
  const weights = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    const weight = array[index] as number;
    if (weight < 0) {
      throw new RangeError(`weights[${index}] must be non-negative`);
    }
    weights[index] = weight;
  }
  return weights;
}

function resolveRobustKernel(
  value: unknown,
  name = "robust",
): IcpRobustKernel | undefined {
  if (value === undefined) {
    return undefined;
  }
  const input = assertVoxelOptions(value, name);
  const kernel = input.kernel;
  if (kernel !== "huber" && kernel !== "tukey" && kernel !== "cauchy") {
    throw new TypeError("robust.kernel must be huber, tukey, or cauchy");
  }
  const scale = assertPositiveNumber(input.scale, "robust.scale");
  return { kernel, scale };
}

function resolveDistanceLimit(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || Number.isNaN(value)) {
    throw new TypeError(`${name} must be a finite non-negative number or Infinity`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  if (value !== Number.POSITIVE_INFINITY && !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite non-negative number or Infinity`);
  }
  return value;
}

function resolveMaxNormalAngle(value: unknown): number {
  if (value === undefined) {
    return Math.PI;
  }
  const angle = assertFiniteNumber(value, "maxNormalAngle");
  if (angle < 0 || angle > Math.PI) {
    throw new RangeError("maxNormalAngle must be between 0 and PI");
  }
  return angle;
}

function resolveTolerance(
  value: unknown,
  name: string,
  fallback: number | undefined,
): number | undefined {
  if (value === undefined) {
    return fallback;
  }
  return assertNonNegativeNumber(value, name);
}

function cloneCloud(cloud: PointCloud): PointCloud {
  const indices = new Int32Array(cloud.size);
  for (let index = 0; index < cloud.size; index++) {
    indices[index] = index;
  }
  return cloud.select(indices);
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

function crossVec3(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
): [number, number, number] {
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}

function sceneExtent(cloud: PointCloud): number {
  const bounds = cloud.bounds();
  if (bounds === undefined) {
    return 0;
  }
  return Math.max(
    bounds.max[0] - bounds.min[0],
    bounds.max[1] - bounds.min[1],
    bounds.max[2] - bounds.min[2],
  );
}

function umeyamaCore(
  source: Float64Array,
  target: Float64Array,
  weights: Float64Array | undefined,
  count: number,
  useScale: boolean,
): UmeyamaResult {
  const identity: UmeyamaResult = {
    rotation: new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
    translation: [0, 0, 0],
    scale: 1,
    status: "degenerate",
  };
  if (count === 0) {
    return identity;
  }
  let totalWeight = 0;
  let sourceMeanX = 0;
  let sourceMeanY = 0;
  let sourceMeanZ = 0;
  let targetMeanX = 0;
  let targetMeanY = 0;
  let targetMeanZ = 0;
  for (let index = 0; index < count; index++) {
    const weight = weights === undefined ? 1 : (weights[index] as number);
    totalWeight += weight;
    const base = index * 3;
    sourceMeanX += weight * (source[base] as number);
    sourceMeanY += weight * (source[base + 1] as number);
    sourceMeanZ += weight * (source[base + 2] as number);
    targetMeanX += weight * (target[base] as number);
    targetMeanY += weight * (target[base + 1] as number);
    targetMeanZ += weight * (target[base + 2] as number);
  }
  if (!(totalWeight > 0) || !Number.isFinite(totalWeight)) {
    return identity;
  }
  sourceMeanX /= totalWeight;
  sourceMeanY /= totalWeight;
  sourceMeanZ /= totalWeight;
  targetMeanX /= totalWeight;
  targetMeanY /= totalWeight;
  targetMeanZ /= totalWeight;

  let sourceVariance = 0;
  const covariance = new Float64Array(9);
  for (let index = 0; index < count; index++) {
    const weight = weights === undefined ? 1 : (weights[index] as number);
    const base = index * 3;
    const spx = (source[base] as number) - sourceMeanX;
    const spy = (source[base + 1] as number) - sourceMeanY;
    const spz = (source[base + 2] as number) - sourceMeanZ;
    const tqx = (target[base] as number) - targetMeanX;
    const tqy = (target[base + 1] as number) - targetMeanY;
    const tqz = (target[base + 2] as number) - targetMeanZ;
    sourceVariance += weight * (spx * spx + spy * spy + spz * spz);
    covariance[0] += weight * tqx * spx;
    covariance[1] += weight * tqx * spy;
    covariance[2] += weight * tqx * spz;
    covariance[3] += weight * tqy * spx;
    covariance[4] += weight * tqy * spy;
    covariance[5] += weight * tqy * spz;
    covariance[6] += weight * tqz * spx;
    covariance[7] += weight * tqz * spy;
    covariance[8] += weight * tqz * spz;
  }
  if (!(sourceVariance > 0) || !Number.isFinite(sourceVariance)) {
    return identity;
  }
  const svd = new SVDFactorization(new DenseMatrix(3, 3, covariance));
  const singular = svd.singularValues();
  const s0 = singular[0] as number;
  const s1 = singular[1] as number;
  const s2 = singular[2] as number;
  if (!(s0 > 0) || !Number.isFinite(s0) || s1 <= RANK_EPSILON * s0) {
    return identity;
  }
  const u = svd.u();
  const v = svd.v();
  const uValues = new Float64Array(9);
  const vValues = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      uValues[row * 3 + column] = u.get(row, column);
      vValues[row * 3 + column] = v.get(row, column);
    }
  }
  const determinant = det3(uValues) * det3(vValues);
  const reflection = determinant < 0 ? -1 : 1;
  const rotation = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        const sign = k === 2 ? reflection : 1;
        sum +=
          (uValues[row * 3 + k] as number) *
          sign *
          (vValues[column * 3 + k] as number);
      }
      rotation[row * 3 + column] = sum;
    }
  }
  let scale = 1;
  if (useScale) {
    scale = (s0 + s1 + reflection * s2) / sourceVariance;
    if (!(scale > 0) || !Number.isFinite(scale)) {
      return {
        ...identity,
        rotation,
        status: "degenerate",
      };
    }
  }
  const rotatedMean = [
    (rotation[0] as number) * sourceMeanX +
      (rotation[1] as number) * sourceMeanY +
      (rotation[2] as number) * sourceMeanZ,
    (rotation[3] as number) * sourceMeanX +
      (rotation[4] as number) * sourceMeanY +
      (rotation[5] as number) * sourceMeanZ,
    (rotation[6] as number) * sourceMeanX +
      (rotation[7] as number) * sourceMeanY +
      (rotation[8] as number) * sourceMeanZ,
  ];
  const translation: [number, number, number] = [
    targetMeanX - scale * (rotatedMean[0] as number),
    targetMeanY - scale * (rotatedMean[1] as number),
    targetMeanZ - scale * (rotatedMean[2] as number),
  ];
  if (
    !Number.isFinite(translation[0]) ||
    !Number.isFinite(translation[1]) ||
    !Number.isFinite(translation[2])
  ) {
    return identity;
  }
  return {
    rotation,
    translation,
    scale,
    status: "converged",
  };
}

function poseFromUmeyama(result: UmeyamaResult): SE3 {
  const rotation = SO3.fromMatrix(result.rotation, { project: true });
  return new SE3(rotation, result.translation);
}

/**
 * Weighted Umeyama/Kabsch alignment from `source` to `target`, both arrays of
 * xyz triples. Returns `target ≈ scale * R * source + t`.
 */
export function alignPoints(
  source: ArrayLike<number>,
  target: ArrayLike<number>,
  options: AlignPointsOptions = {},
): AlignPointsResult {
  const input = assertVoxelOptions(options);
  const scale =
    input.scale === undefined ? false : assertBoolean(input.scale, "scale");
  const sourcePoints = readPointArray(source, "source");
  const targetPoints = readPointArray(target, "target");
  if (sourcePoints.count !== targetPoints.count) {
    throw new RangeError("source and target must have the same number of points");
  }
  const weights = readWeights(input.weights, sourcePoints.count);
  const result = umeyamaCore(
    sourcePoints.points,
    targetPoints.points,
    weights,
    sourcePoints.count,
    scale,
  );
  return {
    pose: poseFromUmeyama(result),
    scale: result.scale,
    status: result.status,
  };
}

export class RegistrationTarget {
  readonly cloud: PointCloud;
  readonly index: KdTree<number>;
  readonly hasNormals: boolean;

  constructor(
    cloud: PointCloud,
    options: RegistrationTargetOptions = {},
  ) {
    if (!(cloud instanceof PointCloud)) {
      throw new TypeError("cloud must be a PointCloud");
    }
    const input = assertVoxelOptions(options);
    let leafSize: number | undefined;
    if (input.leafSize !== undefined) {
      if (
        typeof input.leafSize !== "number" ||
        !Number.isInteger(input.leafSize)
      ) {
        throw new TypeError("leafSize must be an integer");
      }
      if (input.leafSize < 1) {
        throw new RangeError("leafSize must be at least 1");
      }
      leafSize = input.leafSize;
    }
    let estimateNormals: { k?: number } | undefined;
    if (input.estimateNormals !== undefined) {
      const estimate = assertVoxelOptions(
        input.estimateNormals,
        "estimateNormals",
      );
      estimateNormals = {};
      if (estimate.k !== undefined) {
        estimateNormals.k = assertPositiveInteger(estimate.k, "k");
      }
    }
    const targetCloud = cloneCloud(cloud);
    if (estimateNormals !== undefined) {
      targetCloud.estimateNormals(estimateNormals);
    }
    this.cloud = targetCloud;
    this.index = new KdTree<number>({
      dimensions: 3,
      ...(leafSize === undefined ? {} : { leafSize }),
    });
    const entries: Array<[readonly number[], number]> = new Array(
      targetCloud.size,
    );
    const positions = targetCloud.positions;
    for (let index = 0; index < targetCloud.size; index++) {
      const base = index * 3;
      entries[index] = [
        [
          positions[base] as number,
          positions[base + 1] as number,
          positions[base + 2] as number,
        ],
        index,
      ];
    }
    this.index.build(entries);
    this.hasNormals = targetCloud.hasNormals;
  }

  nearest(point: Vec3): { index: number; distanceSquared: number } | undefined {
    const query = readVec3(point, "point");
    if (this.cloud.size === 0) {
      return undefined;
    }
    const nearest = this.index.nearest(query, 1);
    if (nearest.length === 0) {
      return undefined;
    }
    const result = nearest[0]!;
    return {
      index: result.value,
      distanceSquared: result.distance * result.distance,
    };
  }

  validate(): true | string {
    if (!(this.cloud instanceof PointCloud)) {
      return "cloud must be a PointCloud";
    }
    const cloudValidation = this.cloud.validate();
    if (cloudValidation !== true) {
      return `cloud is invalid: ${cloudValidation}`;
    }
    if (!(this.index instanceof KdTree)) {
      return "index must be a KdTree";
    }
    if (this.index.dimensions !== 3) {
      return "index must have three dimensions";
    }
    const indexValidation = this.index.validate();
    if (indexValidation !== true) {
      return `index is invalid: ${indexValidation}`;
    }
    if (this.index.size !== this.cloud.size) {
      return "index size does not match cloud size";
    }
    if (typeof this.hasNormals !== "boolean") {
      return "hasNormals must be a boolean";
    }
    if (this.hasNormals !== this.cloud.hasNormals) {
      return "hasNormals does not match the cloud";
    }
    return true;
  }
}

function resolveIcpOptions(
  value: unknown,
  target: RegistrationTarget,
): ResolvedIcpOptions {
  const input = assertVoxelOptions(value);
  let method: IcpMethod;
  if (input.method === undefined) {
    method = target.hasNormals ? "point-to-plane" : "point-to-point";
  } else if (
    input.method === "point-to-point" ||
    input.method === "point-to-plane"
  ) {
    method = input.method;
  } else {
    throw new TypeError("method must be point-to-point or point-to-plane");
  }
  if (method === "point-to-plane" && !target.hasNormals) {
    throw new TypeError("point-to-plane ICP requires a target with normals");
  }
  let initial = SE3.identity();
  if (input.initial !== undefined) {
    if (!(input.initial instanceof SE3)) {
      throw new TypeError("initial must be an SE3");
    }
    initial = input.initial;
  }
  const maxIterations =
    input.maxIterations === undefined
      ? DEFAULT_MAX_ITERATIONS
      : assertPositiveInteger(input.maxIterations, "maxIterations");
  const maxCorrespondenceDistance = resolveDistanceLimit(
    input.maxCorrespondenceDistance,
    "maxCorrespondenceDistance",
    Number.POSITIVE_INFINITY,
  );
  const maxNormalAngle = resolveMaxNormalAngle(input.maxNormalAngle);
  let trim = DEFAULT_TRIM;
  if (input.trim !== undefined) {
    trim = assertFiniteNumber(input.trim, "trim");
    if (!(trim > 0) || trim > 1) {
      throw new RangeError("trim must be in (0, 1]");
    }
  }
  const robust = resolveRobustKernel(input.robust);
  const reciprocal =
    input.reciprocal === undefined
      ? false
      : assertBoolean(input.reciprocal, "reciprocal");
  const translationTolerance = resolveTolerance(
    input.translationTolerance,
    "translationTolerance",
    undefined,
  );
  const rotationTolerance = resolveTolerance(
    input.rotationTolerance,
    "rotationTolerance",
    DEFAULT_ROTATION_TOLERANCE,
  ) as number;

  let schedule: ResolvedStage[] | undefined;
  if (input.schedule !== undefined) {
    if (
      input.schedule === null ||
      typeof input.schedule !== "object" ||
      typeof (input.schedule as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("schedule must be an array of stages");
    }
    const rawSchedule = input.schedule as ArrayLike<unknown>;
    const length = rawSchedule.length;
    if (!Number.isInteger(length) || length < 0) {
      throw new TypeError("schedule length must be a non-negative integer");
    }
    if (length > 0) {
      schedule = [];
      for (let index = 0; index < length; index++) {
        const stageInput = assertVoxelOptions(
          rawSchedule[index],
          `schedule[${index}]`,
        );
        const voxelSize = assertPositiveNumber(
          stageInput.voxelSize,
          `schedule[${index}].voxelSize`,
        );
        const stageMaxCorrespondence = resolveDistanceLimit(
          stageInput.maxCorrespondenceDistance,
          `schedule[${index}].maxCorrespondenceDistance`,
          maxCorrespondenceDistance,
        );
        const stageMaxIterations =
          stageInput.maxIterations === undefined
            ? maxIterations
            : assertPositiveInteger(
                stageInput.maxIterations,
                `schedule[${index}].maxIterations`,
              );
        schedule.push({
          voxelSize,
          maxCorrespondenceDistance: stageMaxCorrespondence,
          maxIterations: stageMaxIterations,
        });
      }
    }
  }
  return {
    method,
    initial,
    maxIterations,
    maxCorrespondenceDistance,
    maxNormalAngle,
    trim,
    robust,
    reciprocal,
    translationTolerance,
    rotationTolerance,
    schedule,
  };
}

function robustWeight(
  kernel: IcpRobustKernel | undefined,
  residual: number,
): number {
  if (kernel === undefined) {
    return 1;
  }
  const magnitude = Math.abs(residual);
  const scale = kernel.scale;
  if (kernel.kernel === "huber") {
    return magnitude <= scale ? 1 : scale / magnitude;
  }
  if (kernel.kernel === "tukey") {
    if (magnitude >= scale) {
      return 0;
    }
    const ratio = magnitude / scale;
    const value = 1 - ratio * ratio;
    return value * value;
  }
  const ratio = magnitude / scale;
  return 1 / (1 + ratio * ratio);
}

function compareCorrespondences(
  a: Correspondence,
  b: Correspondence,
): number {
  return a.distance - b.distance || a.order - b.order;
}

function selectSmallest(
  items: Correspondence[],
  count: number,
): Correspondence[] {
  if (count >= items.length) {
    return items;
  }
  let low = 0;
  let high = items.length - 1;
  const target = count - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    let pivotIndex = mid;
    if (compareCorrespondences(items[low]!, items[mid]!) < 0) {
      if (compareCorrespondences(items[mid]!, items[high]!) < 0) {
        pivotIndex = mid;
      } else if (compareCorrespondences(items[low]!, items[high]!) < 0) {
        pivotIndex = high;
      } else {
        pivotIndex = low;
      }
    } else if (compareCorrespondences(items[low]!, items[high]!) < 0) {
      pivotIndex = low;
    } else if (compareCorrespondences(items[mid]!, items[high]!) < 0) {
      pivotIndex = high;
    } else {
      pivotIndex = mid;
    }
    const pivot = items[pivotIndex]!;
    const swapPivot = items[high]!;
    items[high] = pivot;
    items[pivotIndex] = swapPivot;
    let store = low;
    for (let index = low; index < high; index++) {
      if (compareCorrespondences(items[index]!, pivot) < 0) {
        const temporary = items[index]!;
        items[index] = items[store]!;
        items[store] = temporary;
        store++;
      }
    }
    const temporary = items[store]!;
    items[store] = items[high]!;
    items[high] = temporary;
    if (store === target) {
      break;
    }
    if (store < target) {
      low = store + 1;
    } else {
      high = store - 1;
    }
  }
  const selected = items.slice(0, count);
  selected.sort((a, b) => a.order - b.order);
  return selected;
}

function readPointCloudSource(source: unknown): {
  cloud: PointCloud;
  target: RegistrationTarget | undefined;
} {
  if (source instanceof RegistrationTarget) {
    return { cloud: source.cloud, target: source };
  }
  if (source instanceof PointCloud) {
    return { cloud: source, target: undefined };
  }
  throw new TypeError("source must be a PointCloud or RegistrationTarget");
}

function gatherCorrespondences(
  sourceCloud: PointCloud,
  sourceTarget: RegistrationTarget | undefined,
  target: RegistrationTarget,
  pose: SE3,
  options: {
    method: IcpMethod;
    maxCorrespondenceDistance: number;
    maxNormalAngle: number;
    trim: number;
    robust: IcpRobustKernel | undefined;
    reciprocal: boolean;
  },
): Correspondence[] {
  const sourcePositions = sourceCloud.positions;
  const sourceNormals = sourceCloud.normals;
  const targetPositions = target.cloud.positions;
  const targetNormals = target.cloud.normals;
  const rotation = pose.rotation.matrix();
  const translation = pose.translation;
  const r00 = rotation[0] as number;
  const r01 = rotation[1] as number;
  const r02 = rotation[2] as number;
  const r10 = rotation[3] as number;
  const r11 = rotation[4] as number;
  const r12 = rotation[5] as number;
  const r20 = rotation[6] as number;
  const r21 = rotation[7] as number;
  const r22 = rotation[8] as number;
  const tx = translation[0];
  const ty = translation[1];
  const tz = translation[2];
  const inverseR00 = r00;
  const inverseR01 = r10;
  const inverseR02 = r20;
  const inverseR10 = r01;
  const inverseR11 = r11;
  const inverseR12 = r21;
  const inverseR20 = r02;
  const inverseR21 = r12;
  const inverseR22 = r22;
  const maxDistance = options.maxCorrespondenceDistance;
  const checkNormals =
    options.method === "point-to-plane" &&
    sourceNormals !== undefined &&
    options.maxNormalAngle < Math.PI;
  const candidates: Correspondence[] = [];

  for (let sourceIndex = 0; sourceIndex < sourceCloud.size; sourceIndex++) {
    const base = sourceIndex * 3;
    const px = sourcePositions[base] as number;
    const py = sourcePositions[base + 1] as number;
    const pz = sourcePositions[base + 2] as number;
    const sx = r00 * px + r01 * py + r02 * pz + tx;
    const sy = r10 * px + r11 * py + r12 * pz + ty;
    const sz = r20 * px + r21 * py + r22 * pz + tz;
    const nearest = target.nearest([sx, sy, sz]);
    if (nearest === undefined) {
      continue;
    }
    const distance = Math.sqrt(nearest.distanceSquared);
    if (distance > maxDistance) {
      continue;
    }
    const targetBase = nearest.index * 3;
    const qx = targetPositions[targetBase] as number;
    const qy = targetPositions[targetBase + 1] as number;
    const qz = targetPositions[targetBase + 2] as number;
    if (options.reciprocal) {
      if (sourceTarget === undefined) {
        throw new TypeError(
          "reciprocal ICP requires a RegistrationTarget for the source",
        );
      }
      const dqx = qx - tx;
      const dqy = qy - ty;
      const dqz = qz - tz;
      const sourceFrameX =
        inverseR00 * dqx + inverseR01 * dqy + inverseR02 * dqz;
      const sourceFrameY =
        inverseR10 * dqx + inverseR11 * dqy + inverseR12 * dqz;
      const sourceFrameZ =
        inverseR20 * dqx + inverseR21 * dqy + inverseR22 * dqz;
      const reverse = sourceTarget.nearest([
        sourceFrameX,
        sourceFrameY,
        sourceFrameZ,
      ]);
      if (reverse === undefined || reverse.index !== sourceIndex) {
        continue;
      }
    }
    let nx = 0;
    let ny = 0;
    let nz = 0;
    if (options.method === "point-to-plane") {
      if (targetNormals === undefined) {
        continue;
      }
      const rawNx = targetNormals[targetBase] as number;
      const rawNy = targetNormals[targetBase + 1] as number;
      const rawNz = targetNormals[targetBase + 2] as number;
      const norm = Math.hypot(rawNx, rawNy, rawNz);
      if (!Number.isFinite(norm) || norm < NORMAL_EPSILON) {
        continue;
      }
      nx = rawNx / norm;
      ny = rawNy / norm;
      nz = rawNz / norm;
      if (checkNormals && sourceNormals !== undefined) {
        const snx = sourceNormals[base] as number;
        const sny = sourceNormals[base + 1] as number;
        const snz = sourceNormals[base + 2] as number;
        const sourceNorm = Math.hypot(snx, sny, snz);
        if (Number.isFinite(sourceNorm) && sourceNorm >= NORMAL_EPSILON) {
          const nsx = (r00 * snx + r01 * sny + r02 * snz) / sourceNorm;
          const nsy = (r10 * snx + r11 * sny + r12 * snz) / sourceNorm;
          const nsz = (r20 * snx + r21 * sny + r22 * snz) / sourceNorm;
          const dot = nsx * nx + nsy * ny + nsz * nz;
          const angle = Math.acos(Math.max(-1, Math.min(1, dot)));
          if (angle > options.maxNormalAngle) {
            continue;
          }
        }
      }
    }
    const order = candidates.length;
    candidates.push({
      order,
      targetIndex: nearest.index,
      sx,
      sy,
      sz,
      qx,
      qy,
      qz,
      nx,
      ny,
      nz,
      distance,
      weight: 1,
    });
  }
  if (candidates.length === 0) {
    return [];
  }
  const keep = Math.max(1, Math.ceil(options.trim * candidates.length));
  const accepted = selectSmallest(candidates, Math.min(keep, candidates.length));
  for (const item of accepted) {
    const residual =
      options.method === "point-to-plane"
        ? (item.sx - item.qx) * item.nx +
          (item.sy - item.qy) * item.ny +
          (item.sz - item.qz) * item.nz
        : item.distance;
    item.weight = robustWeight(options.robust, residual);
  }
  return accepted;
}

function addInformationContribution(
  information: Float64Array,
  pointX: number,
  pointY: number,
  pointZ: number,
  normalX: number,
  normalY: number,
  normalZ: number,
  weight: number,
): void {
  const cross = crossVec3(
    pointX,
    pointY,
    pointZ,
    normalX,
    normalY,
    normalZ,
  );
  const jacobian = [
    normalX,
    normalY,
    normalZ,
    cross[0],
    cross[1],
    cross[2],
  ];
  for (let row = 0; row < 6; row++) {
    const jr = jacobian[row] as number;
    if (jr === 0) {
      continue;
    }
    for (let column = row; column < 6; column++) {
      information[row * 6 + column] =
        (information[row * 6 + column] as number) +
        weight * jr * (jacobian[column] as number);
    }
  }
}

function finalizeInformation(information: Float64Array): Float64Array {
  for (let row = 0; row < 6; row++) {
    for (let column = row + 1; column < 6; column++) {
      information[column * 6 + row] = information[row * 6 + column] as number;
    }
  }
  return information;
}

function solvePointToPlane(
  pairs: readonly Correspondence[],
): PlaneSystemResult {
  const information = new Float64Array(36);
  const rhs = new Float64Array(6);
  for (const pair of pairs) {
    if (pair.weight === 0) {
      continue;
    }
    const residual =
      (pair.sx - pair.qx) * pair.nx +
      (pair.sy - pair.qy) * pair.ny +
      (pair.sz - pair.qz) * pair.nz;
    const cross = crossVec3(
      pair.sx,
      pair.sy,
      pair.sz,
      pair.nx,
      pair.ny,
      pair.nz,
    );
    const jacobian = [
      pair.nx,
      pair.ny,
      pair.nz,
      cross[0],
      cross[1],
      cross[2],
    ];
    for (let row = 0; row < 6; row++) {
      const jr = jacobian[row] as number;
      if (jr === 0) {
        continue;
      }
      rhs[row] = (rhs[row] as number) - pair.weight * jr * residual;
      for (let column = row; column < 6; column++) {
        information[row * 6 + column] =
          (information[row * 6 + column] as number) +
          pair.weight * jr * (jacobian[column] as number);
      }
    }
  }
  finalizeInformation(information);
  for (let index = 0; index < 36; index++) {
    if (!Number.isFinite(information[index])) {
      return { status: "breakdown", information };
    }
  }
  for (let index = 0; index < 6; index++) {
    if (!Number.isFinite(rhs[index])) {
      return { status: "breakdown", information };
    }
  }
  let factorization: CholeskyFactorization;
  try {
    factorization = new CholeskyFactorization(
      new DenseMatrix(6, 6, information),
    );
  } catch {
    return { status: "degenerate", information };
  }
  const diagonal = factorization.diagonal();
  let minimumPivot = Number.POSITIVE_INFINITY;
  let maximumPivot = 0;
  for (let index = 0; index < 6; index++) {
    const value = diagonal[index] as number;
    if (!Number.isFinite(value) || !(value > 0)) {
      return { status: "degenerate", information };
    }
    const pivot = value * value;
    if (pivot < minimumPivot) {
      minimumPivot = pivot;
    }
    if (pivot > maximumPivot) {
      maximumPivot = pivot;
    }
  }
  if (
    !(maximumPivot > 0) ||
    minimumPivot <= maximumPivot * PLANE_CONDITION_EPSILON
  ) {
    return { status: "degenerate", information };
  }
  let delta: Float64Array;
  try {
    delta = factorization.solve(rhs);
  } catch {
    return { status: "degenerate", information };
  }
  for (let index = 0; index < 6; index++) {
    if (!Number.isFinite(delta[index])) {
      return { status: "breakdown", information };
    }
  }
  return {
    status: "ok",
    delta: [
      delta[0] as number,
      delta[1] as number,
      delta[2] as number,
      delta[3] as number,
      delta[4] as number,
      delta[5] as number,
    ],
    information,
  };
}

function buildIcpResult(
  pose: SE3,
  status: SolverStatus,
  iterations: number,
  accepted: readonly Correspondence[],
  sourceCount: number,
  information?: Float64Array,
): IcpResult {
  let squaredSum = 0;
  for (const pair of accepted) {
    squaredSum += pair.distance * pair.distance;
  }
  const rmse =
    accepted.length > 0 ? Math.sqrt(squaredSum / accepted.length) : 0;
  const fitness = sourceCount > 0 ? accepted.length / sourceCount : 0;
  return {
    pose,
    status,
    iterations,
    correspondences: accepted.length,
    rmse,
    fitness,
    ...(information === undefined ? {} : { information }),
  };
}

function buildPlaneInformationFromPairs(
  pairs: readonly Correspondence[],
): Float64Array {
  const information = new Float64Array(36);
  for (const pair of pairs) {
    addInformationContribution(
      information,
      pair.sx,
      pair.sy,
      pair.sz,
      pair.nx,
      pair.ny,
      pair.nz,
      pair.weight,
    );
  }
  return finalizeInformation(information);
}

function runIcpStage(
  sourceCloud: PointCloud,
  sourceTarget: RegistrationTarget | undefined,
  target: RegistrationTarget,
  options: ResolvedIcpOptions,
  initial: SE3,
  maxCorrespondenceDistance: number,
  maxIterations: number,
): IcpResult {
  const extent = sceneExtent(target.cloud);
  const translationTolerance =
    options.translationTolerance ??
    DEFAULT_TRANSLATION_TOLERANCE_FACTOR * extent;
  const rotationTolerance = options.rotationTolerance;
  const minimumCorrespondences =
    options.method === "point-to-plane" ? 6 : 3;
  const gatherOptions = {
    method: options.method,
    maxCorrespondenceDistance,
    maxNormalAngle: options.maxNormalAngle,
    trim: options.trim,
    robust: options.robust,
    reciprocal: options.reciprocal,
  };
  let pose = initial;
  let iterations = 0;
  let status: SolverStatus = "maxIterations";
  let lastAccepted: Correspondence[] = [];

  while (iterations < maxIterations) {
    const accepted = gatherCorrespondences(
      sourceCloud,
      sourceTarget,
      target,
      pose,
      gatherOptions,
    );
    lastAccepted = accepted;
    if (accepted.length < minimumCorrespondences) {
      return buildIcpResult(
        pose,
        "degenerate",
        iterations,
        accepted,
        sourceCloud.size,
      );
    }
    if (options.method === "point-to-point") {
      const sourceArray = new Float64Array(accepted.length * 3);
      const targetArray = new Float64Array(accepted.length * 3);
      const weights = new Float64Array(accepted.length);
      let totalWeight = 0;
      for (let index = 0; index < accepted.length; index++) {
        const pair = accepted[index]!;
        const base = index * 3;
        sourceArray[base] = pair.sx;
        sourceArray[base + 1] = pair.sy;
        sourceArray[base + 2] = pair.sz;
        targetArray[base] = pair.qx;
        targetArray[base + 1] = pair.qy;
        targetArray[base + 2] = pair.qz;
        weights[index] = pair.weight;
        totalWeight += pair.weight;
      }
      if (!(totalWeight > 0)) {
        return buildIcpResult(
          pose,
          "degenerate",
          iterations,
          accepted,
          sourceCloud.size,
        );
      }
      const alignment = umeyamaCore(
        sourceArray,
        targetArray,
        options.robust === undefined ? undefined : weights,
        accepted.length,
        false,
      );
      if (alignment.status !== "converged") {
        return buildIcpResult(
          pose,
          "degenerate",
          iterations,
          accepted,
          sourceCloud.size,
        );
      }
      const delta = poseFromUmeyama(alignment);
      const xi = delta.log();
      const translationUpdate = Math.hypot(xi[0], xi[1], xi[2]);
      const rotationUpdate = Math.hypot(xi[3], xi[4], xi[5]);
      pose = delta.compose(pose);
      iterations++;
      if (
        translationUpdate <= translationTolerance &&
        rotationUpdate <= rotationTolerance
      ) {
        status = "converged";
        break;
      }
      status = "maxIterations";
    } else {
      const system = solvePointToPlane(accepted);
      if (system.status !== "ok" || system.delta === undefined) {
        return buildIcpResult(
          pose,
          system.status === "breakdown" ? "breakdown" : "degenerate",
          iterations,
          accepted,
          sourceCloud.size,
        );
      }
      const delta = system.delta;
      const translationUpdate = Math.hypot(delta[0], delta[1], delta[2]);
      const rotationUpdate = Math.hypot(delta[3], delta[4], delta[5]);
      pose = SE3.exp(delta).compose(pose);
      iterations++;
      if (
        translationUpdate <= translationTolerance &&
        rotationUpdate <= rotationTolerance
      ) {
        status = "converged";
        break;
      }
      status = "maxIterations";
    }
  }

  const finalAccepted = gatherCorrespondences(
    sourceCloud,
    sourceTarget,
    target,
    pose,
    gatherOptions,
  );
  let finalStatus: SolverStatus = status;
  if (finalAccepted.length < minimumCorrespondences) {
    finalStatus = "degenerate";
  }
  const information =
    options.method === "point-to-plane" &&
    finalStatus !== "degenerate" &&
    finalAccepted.length > 0
      ? buildPlaneInformationFromPairs(finalAccepted)
      : undefined;
  return buildIcpResult(
    pose,
    finalStatus,
    iterations,
    finalAccepted.length > 0 ? finalAccepted : lastAccepted,
    sourceCloud.size,
    information,
  );
}

export function icp(
  source: PointCloud | RegistrationTarget,
  target: RegistrationTarget,
  options: IcpOptions = {},
): IcpResult {
  if (!(target instanceof RegistrationTarget)) {
    throw new TypeError("target must be a RegistrationTarget");
  }
  const resolvedSource = readPointCloudSource(source);
  const resolved = resolveIcpOptions(options, target);
  if (resolved.reciprocal && resolvedSource.target === undefined) {
    throw new TypeError(
      "reciprocal ICP requires a RegistrationTarget for the source",
    );
  }
  if (resolved.schedule === undefined) {
    return runIcpStage(
      resolvedSource.cloud,
      resolvedSource.target,
      target,
      resolved,
      resolved.initial,
      resolved.maxCorrespondenceDistance,
      resolved.maxIterations,
    );
  }
  let currentPose = resolved.initial;
  let totalIterations = 0;
  let lastResult: IcpResult | undefined;
  for (const stage of resolved.schedule) {
    const stageCloud = resolvedSource.cloud.voxelDownsample(stage.voxelSize);
    const stageSourceTarget = resolved.reciprocal
      ? new RegistrationTarget(stageCloud)
      : undefined;
    const result = runIcpStage(
      stageCloud,
      stageSourceTarget,
      target,
      resolved,
      currentPose,
      stage.maxCorrespondenceDistance,
      stage.maxIterations,
    );
    totalIterations += result.iterations;
    lastResult = result;
    currentPose = result.pose;
    if (result.status === "degenerate" || result.status === "breakdown") {
      break;
    }
  }
  if (lastResult === undefined) {
    return runIcpStage(
      resolvedSource.cloud,
      resolvedSource.target,
      target,
      resolved,
      resolved.initial,
      resolved.maxCorrespondenceDistance,
      resolved.maxIterations,
    );
  }
  return {
    ...lastResult,
    iterations: totalIterations,
  };
}

function downsampleDepthRaster(source: Raster): Raster {
  const width = Math.ceil(source.width / 2);
  const height = Math.ceil(source.height / 2);
  const result = new Raster({
    width,
    height,
    channels: 1,
    type: "float32",
  });
  const data = result.data as Float32Array;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      let count = 0;
      for (let dy = 0; dy < 2; dy++) {
        const sy = y * 2 + dy;
        if (sy >= source.height) {
          continue;
        }
        for (let dx = 0; dx < 2; dx++) {
          const sx = x * 2 + dx;
          if (sx >= source.width) {
            continue;
          }
          const depth = source.get(sx, sy, 0);
          if (Number.isFinite(depth) && depth > 0) {
            sum += depth;
            count++;
          }
        }
      }
      data[y * width + x] = count > 0 ? sum / count : Number.NaN;
    }
  }
  return result;
}

function normalizeNormal(
  x: number,
  y: number,
  z: number,
): [number, number, number] | undefined {
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return undefined;
  }
  const length = Math.hypot(x, y, z);
  if (!(length >= NORMAL_EPSILON)) {
    return undefined;
  }
  return [x / length, y / length, z / length];
}

function downsampleNormalsRaster(source: Raster): Raster {
  const width = Math.ceil(source.width / 2);
  const height = Math.ceil(source.height / 2);
  const result = new Raster({
    width,
    height,
    channels: 3,
    type: "float32",
  });
  const data = result.data as Float32Array;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sumX = 0;
      let sumY = 0;
      let sumZ = 0;
      let count = 0;
      for (let dy = 0; dy < 2; dy++) {
        const sy = y * 2 + dy;
        if (sy >= source.height) {
          continue;
        }
        for (let dx = 0; dx < 2; dx++) {
          const sx = x * 2 + dx;
          if (sx >= source.width) {
            continue;
          }
          const normal = normalizeNormal(
            source.get(sx, sy, 0),
            source.get(sx, sy, 1),
            source.get(sx, sy, 2),
          );
          if (normal !== undefined) {
            sumX += normal[0];
            sumY += normal[1];
            sumZ += normal[2];
            count++;
          }
        }
      }
      const normalized =
        count > 0 ? normalizeNormal(sumX, sumY, sumZ) : undefined;
      const base = (y * width + x) * 3;
      if (normalized !== undefined) {
        data[base] = normalized[0];
        data[base + 1] = normalized[1];
        data[base + 2] = normalized[2];
      } else {
        data[base] = 0;
        data[base + 1] = 0;
        data[base + 2] = 0;
      }
    }
  }
  return result;
}

function readRasterNormal(
  raster: Raster,
  x: number,
  y: number,
): [number, number, number] | undefined {
  if (x < 0 || y < 0 || x >= raster.width || y >= raster.height) {
    return undefined;
  }
  return normalizeNormal(
    raster.get(x, y, 0),
    raster.get(x, y, 1),
    raster.get(x, y, 2),
  );
}

interface ModelPrediction {
  qx: number;
  qy: number;
  qz: number;
  nx: number;
  ny: number;
  nz: number;
}

function sampleModelPrediction(
  depth: Raster,
  normals: Raster,
  camera: PinholeCamera,
  u: number,
  v: number,
): ModelPrediction | undefined {
  const width = depth.width;
  const height = depth.height;
  const nearestX = Math.round(u);
  const nearestY = Math.round(v);
  if (
    nearestX < 0 ||
    nearestY < 0 ||
    nearestX >= width ||
    nearestY >= height
  ) {
    return undefined;
  }
  const x0 = Math.floor(u);
  const y0 = Math.floor(v);
  if (x0 >= 0 && y0 >= 0 && x0 + 1 < width && y0 + 1 < height) {
    const fx = u - x0;
    const fy = v - y0;
    const d00 = depth.get(x0, y0, 0);
    const d10 = depth.get(x0 + 1, y0, 0);
    const d01 = depth.get(x0, y0 + 1, 0);
    const d11 = depth.get(x0 + 1, y0 + 1, 0);
    if (
      Number.isFinite(d00) &&
      d00 > 0 &&
      Number.isFinite(d10) &&
      d10 > 0 &&
      Number.isFinite(d01) &&
      d01 > 0 &&
      Number.isFinite(d11) &&
      d11 > 0
    ) {
      const interpolatedDepth =
        d00 * (1 - fx) * (1 - fy) +
        d10 * fx * (1 - fy) +
        d01 * (1 - fx) * fy +
        d11 * fx * fy;
      if (Number.isFinite(interpolatedDepth) && interpolatedDepth > 0) {
        const n00 = readRasterNormal(normals, x0, y0);
        const n10 = readRasterNormal(normals, x0 + 1, y0);
        const n01 = readRasterNormal(normals, x0, y0 + 1);
        const n11 = readRasterNormal(normals, x0 + 1, y0 + 1);
        if (
          n00 !== undefined &&
          n10 !== undefined &&
          n01 !== undefined &&
          n11 !== undefined
        ) {
          const w00 = (1 - fx) * (1 - fy);
          const w10 = fx * (1 - fy);
          const w01 = (1 - fx) * fy;
          const w11 = fx * fy;
          const normal = normalizeNormal(
            n00[0] * w00 + n10[0] * w10 + n01[0] * w01 + n11[0] * w11,
            n00[1] * w00 + n10[1] * w10 + n01[1] * w01 + n11[1] * w11,
            n00[2] * w00 + n10[2] * w10 + n01[2] * w01 + n11[2] * w11,
          );
          if (normal !== undefined) {
            const point = camera.unproject(u, v, interpolatedDepth);
            return {
              qx: point[0],
              qy: point[1],
              qz: point[2],
              nx: normal[0],
              ny: normal[1],
              nz: normal[2],
            };
          }
        }
      }
    }
  }
  const depthValue = depth.get(nearestX, nearestY, 0);
  if (!Number.isFinite(depthValue) || depthValue <= 0) {
    return undefined;
  }
  const normal = readRasterNormal(normals, nearestX, nearestY);
  if (normal === undefined) {
    return undefined;
  }
  const point = camera.unproject(nearestX, nearestY, depthValue);
  return {
    qx: point[0],
    qy: point[1],
    qz: point[2],
    nx: normal[0],
    ny: normal[1],
    nz: normal[2],
  };
}

function computeFrameNormals(
  depth: Raster,
  camera: PinholeCamera,
): Float32Array {
  const width = depth.width;
  const height = depth.height;
  const normals = new Float32Array(width * height * 3);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const center = depth.get(x, y, 0);
      const left = depth.get(x - 1, y, 0);
      const right = depth.get(x + 1, y, 0);
      const up = depth.get(x, y - 1, 0);
      const down = depth.get(x, y + 1, 0);
      if (
        !Number.isFinite(center) ||
        center <= 0 ||
        !Number.isFinite(left) ||
        left <= 0 ||
        !Number.isFinite(right) ||
        right <= 0 ||
        !Number.isFinite(up) ||
        up <= 0 ||
        !Number.isFinite(down) ||
        down <= 0
      ) {
        continue;
      }
      const leftPoint = camera.unproject(x - 1, y, left);
      const rightPoint = camera.unproject(x + 1, y, right);
      const upPoint = camera.unproject(x, y - 1, up);
      const downPoint = camera.unproject(x, y + 1, down);
      const du = [
        rightPoint[0] - leftPoint[0],
        rightPoint[1] - leftPoint[1],
        rightPoint[2] - leftPoint[2],
      ];
      const dv = [
        downPoint[0] - upPoint[0],
        downPoint[1] - upPoint[1],
        downPoint[2] - upPoint[2],
      ];
      const normal = normalizeNormal(
        -(du[1] * dv[2] - du[2] * dv[1]),
        -(du[2] * dv[0] - du[0] * dv[2]),
        -(du[0] * dv[1] - du[1] * dv[0]),
      );
      if (normal !== undefined) {
        const base = (y * width + x) * 3;
        normals[base] = normal[0];
        normals[base + 1] = normal[1];
        normals[base + 2] = normal[2];
      }
    }
  }
  return normals;
}

function gatherProjectiveCorrespondences(
  frameDepth: Raster,
  frameCamera: PinholeCamera,
  modelDepth: Raster,
  modelNormals: Raster,
  modelCamera: PinholeCamera,
  frameNormals: Float32Array | undefined,
  relativePose: SE3,
  options: {
    maxDistance: number;
    maxNormalAngle: number;
    robust: IcpRobustKernel | undefined;
  },
): Correspondence[] {
  const rotation = relativePose.rotation.matrix();
  const translation = relativePose.translation;
  const r00 = rotation[0] as number;
  const r01 = rotation[1] as number;
  const r02 = rotation[2] as number;
  const r10 = rotation[3] as number;
  const r11 = rotation[4] as number;
  const r12 = rotation[5] as number;
  const r20 = rotation[6] as number;
  const r21 = rotation[7] as number;
  const r22 = rotation[8] as number;
  const tx = translation[0];
  const ty = translation[1];
  const tz = translation[2];
  const pairs: Correspondence[] = [];
  const checkNormalAngle =
    frameNormals !== undefined && options.maxNormalAngle < Math.PI;
  for (let y = 0; y < frameDepth.height; y++) {
    for (let x = 0; x < frameDepth.width; x++) {
      const depth = frameDepth.get(x, y, 0);
      if (!Number.isFinite(depth) || depth <= 0) {
        continue;
      }
      const framePoint = frameCamera.unproject(x, y, depth);
      const sx =
        r00 * framePoint[0] + r01 * framePoint[1] + r02 * framePoint[2] + tx;
      const sy =
        r10 * framePoint[0] + r11 * framePoint[1] + r12 * framePoint[2] + ty;
      const sz =
        r20 * framePoint[0] + r21 * framePoint[1] + r22 * framePoint[2] + tz;
      const projected = modelCamera.project([sx, sy, sz]);
      if (projected === undefined) {
        continue;
      }
      const prediction = sampleModelPrediction(
        modelDepth,
        modelNormals,
        modelCamera,
        projected[0],
        projected[1],
      );
      if (prediction === undefined) {
        continue;
      }
      const dx = sx - prediction.qx;
      const dy = sy - prediction.qy;
      const dz = sz - prediction.qz;
      const distance = Math.hypot(dx, dy, dz);
      if (distance > options.maxDistance) {
        continue;
      }
      if (checkNormalAngle && frameNormals !== undefined) {
        const base = (y * frameDepth.width + x) * 3;
        const snx = frameNormals[base] as number;
        const sny = frameNormals[base + 1] as number;
        const snz = frameNormals[base + 2] as number;
        const sourceNorm = Math.hypot(snx, sny, snz);
        if (Number.isFinite(sourceNorm) && sourceNorm >= NORMAL_EPSILON) {
          const nsx = (r00 * snx + r01 * sny + r02 * snz) / sourceNorm;
          const nsy = (r10 * snx + r11 * sny + r12 * snz) / sourceNorm;
          const nsz = (r20 * snx + r21 * sny + r22 * snz) / sourceNorm;
          const dot =
            nsx * prediction.nx +
            nsy * prediction.ny +
            nsz * prediction.nz;
          const angle = Math.acos(Math.max(-1, Math.min(1, dot)));
          if (angle > options.maxNormalAngle) {
            continue;
          }
        }
      }
      const residual =
        dx * prediction.nx + dy * prediction.ny + dz * prediction.nz;
      const order = pairs.length;
      pairs.push({
        order,
        targetIndex: 0,
        sx,
        sy,
        sz,
        qx: prediction.qx,
        qy: prediction.qy,
        qz: prediction.qz,
        nx: prediction.nx,
        ny: prediction.ny,
        nz: prediction.nz,
        distance,
        weight: robustWeight(options.robust, residual),
      });
    }
  }
  return pairs;
}

function sceneExtentFromDepth(depth: Raster): number {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = 0;
  for (let y = 0; y < depth.height; y++) {
    for (let x = 0; x < depth.width; x++) {
      const value = depth.get(x, y, 0);
      if (Number.isFinite(value) && value > 0) {
        if (value < minimum) minimum = value;
        if (value > maximum) maximum = value;
      }
    }
  }
  if (!Number.isFinite(minimum)) return 0;
  return maximum - minimum;
}

function countValidDepthPixels(depth: Raster): number {
  let count = 0;
  for (let y = 0; y < depth.height; y++) {
    for (let x = 0; x < depth.width; x++) {
      const value = depth.get(x, y, 0);
      if (Number.isFinite(value) && value > 0) {
        count++;
      }
    }
  }
  return count;
}

function projectiveInformationInWorld(
  pairs: readonly Correspondence[],
  modelPose: SE3,
): Float64Array {
  const rotation = modelPose.rotation.matrix();
  const translation = modelPose.translation;
  const information = new Float64Array(36);
  for (const pair of pairs) {
    const px =
      (rotation[0] as number) * pair.sx +
      (rotation[1] as number) * pair.sy +
      (rotation[2] as number) * pair.sz +
      translation[0];
    const py =
      (rotation[3] as number) * pair.sx +
      (rotation[4] as number) * pair.sy +
      (rotation[5] as number) * pair.sz +
      translation[1];
    const pz =
      (rotation[6] as number) * pair.sx +
      (rotation[7] as number) * pair.sy +
      (rotation[8] as number) * pair.sz +
      translation[2];
    const nx =
      (rotation[0] as number) * pair.nx +
      (rotation[1] as number) * pair.ny +
      (rotation[2] as number) * pair.nz;
    const ny =
      (rotation[3] as number) * pair.nx +
      (rotation[4] as number) * pair.ny +
      (rotation[5] as number) * pair.nz;
    const nz =
      (rotation[6] as number) * pair.nx +
      (rotation[7] as number) * pair.ny +
      (rotation[8] as number) * pair.nz;
    addInformationContribution(
      information,
      px,
      py,
      pz,
      nx,
      ny,
      nz,
      pair.weight,
    );
  }
  return finalizeInformation(information);
}

export function projectiveIcp(
  frame: ProjectiveIcpFrame,
  model: ProjectiveIcpModel,
  options: ProjectiveIcpOptions = {},
): IcpResult {
  if (frame === null || typeof frame !== "object") {
    throw new TypeError("frame must be an object with depth and camera");
  }
  if (model === null || typeof model !== "object") {
    throw new TypeError("model must be an object with depth, normals, camera, and pose");
  }
  if (!(frame.depth instanceof Raster)) {
    throw new TypeError("frame.depth must be a Raster");
  }
  if (!(frame.camera instanceof PinholeCamera)) {
    throw new TypeError("frame.camera must be a PinholeCamera");
  }
  if (!(model.depth instanceof Raster)) {
    throw new TypeError("model.depth must be a Raster");
  }
  if (!(model.normals instanceof Raster)) {
    throw new TypeError("model.normals must be a Raster");
  }
  if (!(model.camera instanceof PinholeCamera)) {
    throw new TypeError("model.camera must be a PinholeCamera");
  }
  if (!(model.pose instanceof SE3)) {
    throw new TypeError("model.pose must be an SE3");
  }
  if (
    model.normals.width !== model.depth.width ||
    model.normals.height !== model.depth.height
  ) {
    throw new RangeError("model normals must match model depth dimensions");
  }
  if (model.normals.channels < 3) {
    throw new RangeError("model normals raster must have three channels");
  }
  const input = assertVoxelOptions(options);
  let initial = SE3.identity();
  if (input.initial !== undefined) {
    if (!(input.initial instanceof SE3)) {
      throw new TypeError("initial must be an SE3");
    }
    initial = input.initial;
  }
  let levels = DEFAULT_LEVELS;
  if (input.levels !== undefined) {
    levels = assertPositiveInteger(input.levels, "levels");
  }
  let iterations: number[];
  if (input.iterations === undefined) {
    if (levels === 3) {
      iterations = [...DEFAULT_LEVEL_ITERATIONS];
    } else {
      iterations = new Array<number>(levels);
      for (let index = 0; index < levels; index++) {
        const fromEnd = levels - 1 - index;
        iterations[index] = fromEnd >= 2 ? 10 : fromEnd === 1 ? 5 : 4;
      }
    }
  } else {
    if (
      input.iterations === null ||
      typeof input.iterations !== "object" ||
      typeof (input.iterations as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("iterations must be an array of positive integers");
    }
    const raw = input.iterations as ArrayLike<unknown>;
    const length = raw.length;
    if (!Number.isInteger(length) || length < 1) {
      throw new RangeError("iterations must have at least one level");
    }
    iterations = new Array<number>(length);
    for (let index = 0; index < length; index++) {
      iterations[index] = assertPositiveInteger(
        raw[index],
        `iterations[${index}]`,
      );
    }
    if (input.levels === undefined) {
      levels = length;
    } else if (levels !== length) {
      throw new RangeError("levels must match the length of iterations");
    }
  }
  const maxDistance = resolveDistanceLimit(
    input.maxDistance,
    "maxDistance",
    Number.POSITIVE_INFINITY,
  );
  const maxNormalAngle = resolveMaxNormalAngle(input.maxNormalAngle);
  const robust = resolveRobustKernel(input.robust);

  const frameDepths: Raster[] = [frame.depth];
  const modelDepths: Raster[] = [model.depth];
  const modelNormalsLevels: Raster[] = [model.normals];
  for (let level = 1; level < levels; level++) {
    frameDepths.push(downsampleDepthRaster(frameDepths[level - 1]!));
    modelDepths.push(downsampleDepthRaster(modelDepths[level - 1]!));
    modelNormalsLevels.push(
      downsampleNormalsRaster(modelNormalsLevels[level - 1]!),
    );
  }
  const frameCameras: PinholeCamera[] = [];
  const modelCameras: PinholeCamera[] = [];
  let scale = 1;
  for (let level = 0; level < levels; level++) {
    frameCameras.push(frame.camera.scaled(scale));
    modelCameras.push(model.camera.scaled(scale));
    scale *= 0.5;
  }

  let relativePose = model.pose.inverse().compose(initial);
  let totalIterations = 0;
  let status: SolverStatus = "maxIterations";
  const gatherOptions = { maxDistance, maxNormalAngle, robust };
  const translationTolerance =
    DEFAULT_TRANSLATION_TOLERANCE_FACTOR *
    Math.max(sceneExtentFromDepth(modelDepths[0]!), 1e-12);

  for (let level = levels - 1; level >= 0; level--) {
    const budget = iterations[levels - 1 - level]!;
    const frameNormals =
      maxNormalAngle < Math.PI
        ? computeFrameNormals(frameDepths[level]!, frameCameras[level]!)
        : undefined;
    let levelConverged = false;
    for (let iteration = 0; iteration < budget; iteration++) {
      const pairs = gatherProjectiveCorrespondences(
        frameDepths[level]!,
        frameCameras[level]!,
        modelDepths[level]!,
        modelNormalsLevels[level]!,
        modelCameras[level]!,
        frameNormals,
        relativePose,
        gatherOptions,
      );
      if (pairs.length < 6) {
        const pose = model.pose.compose(relativePose);
        return buildIcpResult(
          pose,
          "degenerate",
          totalIterations,
          pairs,
          countValidDepthPixels(frameDepths[0]!),
        );
      }
      const system = solvePointToPlane(pairs);
      if (system.status !== "ok" || system.delta === undefined) {
        const pose = model.pose.compose(relativePose);
        return buildIcpResult(
          pose,
          system.status === "breakdown" ? "breakdown" : "degenerate",
          totalIterations,
          pairs,
          countValidDepthPixels(frameDepths[0]!),
        );
      }
      const delta = system.delta;
      const translationUpdate = Math.hypot(delta[0], delta[1], delta[2]);
      const rotationUpdate = Math.hypot(delta[3], delta[4], delta[5]);
      relativePose = SE3.exp(delta).compose(relativePose);
      totalIterations++;
      if (
        translationUpdate <= translationTolerance &&
        rotationUpdate <= DEFAULT_ROTATION_TOLERANCE
      ) {
        levelConverged = true;
        break;
      }
    }
    status = levelConverged ? "converged" : "maxIterations";
  }

  const finalRelativePose = relativePose;
  const finalFrameNormals =
    maxNormalAngle < Math.PI
      ? computeFrameNormals(frameDepths[0]!, frameCameras[0]!)
      : undefined;
  const finalPairs = gatherProjectiveCorrespondences(
    frameDepths[0]!,
    frameCameras[0]!,
    modelDepths[0]!,
    modelNormalsLevels[0]!,
    modelCameras[0]!,
    finalFrameNormals,
    finalRelativePose,
    gatherOptions,
  );
  let finalStatus: SolverStatus = status;
  if (finalPairs.length < 6) {
    finalStatus = "degenerate";
  }
  const finalPose = model.pose.compose(finalRelativePose);
  const sourceCount = countValidDepthPixels(frameDepths[0]!);
  const information =
    finalStatus !== "degenerate" && finalPairs.length > 0
      ? projectiveInformationInWorld(finalPairs, model.pose)
      : undefined;
  return buildIcpResult(
    finalPose,
    finalStatus,
    totalIterations,
    finalPairs,
    sourceCount,
    information,
  );
}
