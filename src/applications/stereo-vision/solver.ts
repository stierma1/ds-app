import {
  ContainerBase,
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readObject,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import {
  PinholeCamera,
  PointCloud,
  RegistrationTarget,
  TSDFVolume,
  icp,
} from "../../reconstruction/index.ts";
import type { PinholeIntrinsics } from "../../reconstruction/index.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  Raster,
  SE3,
  ScaleSpacePyramid,
  VocabularyTree,
  describeKeypoints,
} from "../../vision/index.ts";
import type { DescribeOptions, ScaleSpaceOptions } from "../../vision/index.ts";
import { detectKeypoints } from "./detect.ts";
import {
  deserializeGeometryResult,
  estimateGeometry,
  geometryResidual,
  serializeGeometryResult,
} from "./geometry.ts";
import { matchDescriptors } from "./matching.ts";
import type { MatchSet } from "./matching.ts";
import { rectify } from "./rectification.ts";
import { computeDisparity, disparityToDepth } from "./stereo.ts";
import type {
  CameraIntrinsics,
  DetectOptions,
  DisparityResult,
  FuseOptions,
  FuseResult,
  GeometryOptions,
  GeometryResult,
  MatchOptions,
  RectifiedPair,
  RectifyOptions,
  SolverView,
  StereoOptions,
  StereoOptions as _StereoOptions,
} from "./types.ts";

let _unusedStereoOptions: _StereoOptions | undefined;

function assertId(id: unknown): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError("id must be a non-empty string");
  }
}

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

function assertPositiveNumber(value: unknown, name: string): number {
  const number = assertFiniteNumber(value, name);
  if (number <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return number;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function readIntrinsics(value: unknown): CameraIntrinsics | undefined {
  if (value === undefined) {
    return undefined;
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("intrinsics must be an object");
  }
  const input = value as Record<string, unknown>;
  const camera = new PinholeCamera(input as unknown as PinholeIntrinsics);
  return {
    fx: camera.fx,
    fy: camera.fy,
    cx: camera.cx,
    cy: camera.cy,
    skew: camera.skew,
  };
}

function stableKey(value: unknown): string {
  if (value === undefined) {
    return "undefined";
  }
  if (value === null) {
    return "null";
  }
  const type = typeof value;
  if (type === "number" || type === "boolean" || type === "string") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stableKey(item)).join(",")}]`;
  }
  if (type === "object") {
    const object = value as Record<string, unknown>;
    if (typeof object.serialize === "function") {
      try {
        return `serialize:${(object.serialize as () => string).call(value)}`;
      } catch {
        return "object";
      }
    }
    const keys = Object.keys(object)
      .filter((key) => object[key] !== undefined)
      .sort();
    return `{${keys
      .map((key) => `${JSON.stringify(key)}:${stableKey(object[key])}`)
      .join(",")}}`;
  }
  return String(value);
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
    const object = value as Record<string, unknown>;
    if (typeof object.serialize === "function") {
      return undefined;
    }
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

function deserializeRaster(json: unknown): Raster {
  const buffer = Raster.deserialize(json);
  return Raster.from(buffer.width, buffer.height, buffer.data, {
    channels: buffer.channels,
    type: buffer.type,
  });
}

interface FeatureCache {
  key: string;
  options: unknown;
  result: {
    keypoints: KeypointSet;
    descriptors: DescriptorMatrix | BinaryDescriptorSet;
  };
}

class ViewRecord implements SolverView {
  readonly id: string;
  image: Raster;
  intrinsics: CameraIntrinsics | undefined;
  feature: FeatureCache | undefined;
  featureVersion = 0;
  readonly pairKeys = new Set<string>();

  constructor(
    id: string,
    image: Raster,
    intrinsics: CameraIntrinsics | undefined,
  ) {
    this.id = id;
    this.image = image;
    this.intrinsics = intrinsics;
  }

  get keypoints(): KeypointSet | undefined {
    return this.feature?.result.keypoints;
  }

  get descriptors():
    | DescriptorMatrix
    | BinaryDescriptorSet
    | undefined {
    return this.feature?.result.descriptors;
  }

  get pyramid(): ScaleSpacePyramid | undefined {
    return undefined;
  }

  get featureOptions(): (DetectOptions & DescribeOptions) | undefined {
    return this.feature?.options as (DetectOptions & DescribeOptions) | undefined;
  }

  clearFeature(): void {
    this.feature = undefined;
    this.featureVersion++;
  }
}

interface PairCache {
  key: string;
  matches?: { key: string; value: MatchSet };
  matchesKey: string;
  geometry?: {
    key: string;
    value: GeometryResult;
    options: GeometryOptions;
    threshold: number;
  };
  rectified?: { key: string; value: RectifiedPair };
  disparity?: { key: string; value: DisparityResult };
}

function pairKey(a: string, b: string): string {
  return `${a}\u0000${b}`;
}

function splitPairKey(key: string): [string, string] {
  const index = key.indexOf("\u0000");
  return [key.slice(0, index), key.slice(index + 1)];
}

function extractDetectOptions(
  options: Record<string, unknown>,
): DetectOptions {
  const result: DetectOptions = {};
  if (options.maxKeypoints !== undefined) {
    result.maxKeypoints = options.maxKeypoints as number;
  }
  if (options.contrastThreshold !== undefined) {
    result.contrastThreshold = options.contrastThreshold as number;
  }
  if (options.edgeThreshold !== undefined) {
    result.edgeThreshold = options.edgeThreshold as number;
  }
  if (options.suppression !== undefined) {
    result.suppression = options.suppression as DetectOptions["suppression"];
  }
  if (
    options.pyramid !== undefined &&
    typeof (options.pyramid as { level?: unknown }).level !== "function"
  ) {
    result.pyramid = options.pyramid as ScaleSpaceOptions;
  } else if (options.pyramidOptions !== undefined) {
    result.pyramid = options.pyramidOptions as ScaleSpaceOptions;
  }
  return result;
}

function extractDescribeOptions(
  options: Record<string, unknown>,
): DescribeOptions {
  const result: DescribeOptions = {};
  const keys: (keyof DescribeOptions)[] = [
    "kind",
    "seed",
    "gridSize",
    "bins",
    "magnification",
    "clip",
    "patchSize",
    "bits",
    "border",
    "pyramidOptions",
    "assignOrientation",
  ];
  for (const key of keys) {
    if (options[key] !== undefined) {
      (result as Record<string, unknown>)[key] = options[key];
    }
  }
  if (
    options.pyramid !== undefined &&
    typeof (options.pyramid as { level?: unknown }).level === "function"
  ) {
    result.pyramid = options.pyramid as ScaleSpacePyramid;
  }
  return result;
}

function median(values: number[]): number {
  if (values.length === 0) {
    return Number.NaN;
  }
  const sorted = values.slice().sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 === 0
    ? 0.5 * ((sorted[middle - 1] as number) + (sorted[middle] as number))
    : (sorted[middle] as number);
}

/**
 * Stateful A18 stereo vision solver. Stores named views in a Part 8
 * `HashMap`, computes features lazily, caches per-pair match/geometry/
 * rectification/disparity results, and supports multi-pair TSDF fusion.
 */
export class StereoVisionSolver extends ContainerBase<SolverView> {
  private readonly _views = new HashMap<string, ViewRecord>();
  private readonly _pairs = new HashMap<string, PairCache>();
  private _treeCache:
    | {
        key: string;
        tree: VocabularyTree<string>;
      }
    | undefined;

  constructor(options: { capacity?: number } = {}) {
    super();
    if (
      options === null ||
      typeof options !== "object" ||
      Array.isArray(options)
    ) {
      throw new TypeError("options must be an object");
    }
    if (options.capacity !== undefined) {
      if (
        typeof options.capacity !== "number" ||
        !Number.isInteger(options.capacity) ||
        options.capacity < 0
      ) {
        throw new TypeError("capacity must be a non-negative integer");
      }
      this._views.reserve(options.capacity);
    }
  }

  private _record(id: string): ViewRecord {
    assertId(id);
    const record = this._views.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown view ${id}`);
    }
    return record;
  }

  private _pair(a: string, b: string): PairCache {
    const key = pairKey(a, b);
    let pair = this._pairs.get(key);
    if (pair === undefined) {
      pair = { key, matchesKey: "" };
      this._pairs.set(key, pair);
    }
    return pair;
  }

  private _invalidateViewCaches(id: string): void {
    const toDelete: string[] = [];
    for (const [key] of this._pairs) {
      const [a, b] = splitPairKey(key);
      if (a === id || b === id) {
        toDelete.push(key);
      }
    }
    for (const key of toDelete) {
      this._pairs.delete(key);
    }
    this._treeCache = undefined;
  }

  addView(id: string, image: Raster, intrinsics?: CameraIntrinsics): this {
    assertId(id);
    if (!(image instanceof Raster)) {
      throw new TypeError("image must be a Raster");
    }
    if (this._views.has(id)) {
      throw new RangeError(`view ${id} already exists`);
    }
    const normalizedIntrinsics = readIntrinsics(intrinsics);
    const record = new ViewRecord(id, image, normalizedIntrinsics);
    this._views.set(id, record);
    this._size = this._views.size;
    this._invalidateViewCaches(id);
    this.touch();
    return this;
  }

  setView(id: string, image: Raster, intrinsics?: CameraIntrinsics): this {
    assertId(id);
    if (!(image instanceof Raster)) {
      throw new TypeError("image must be a Raster");
    }
    const normalizedIntrinsics = readIntrinsics(intrinsics);
    const existing = this._views.get(id);
    if (existing === undefined) {
      return this.addView(id, image, intrinsics);
    }
    existing.image = image;
    existing.intrinsics = normalizedIntrinsics;
    existing.clearFeature();
    this._invalidateViewCaches(id);
    this.touch();
    return this;
  }

  hasView(id: string): boolean {
    assertId(id);
    return this._views.has(id);
  }

  removeView(id: string): boolean {
    assertId(id);
    const removed = this._views.delete(id);
    if (removed) {
      this._invalidateViewCaches(id);
      this._size = this._views.size;
      this.touch();
    }
    return removed;
  }

  view(id: string): SolverView | undefined {
    assertId(id);
    return this._views.get(id);
  }

  features(
    id: string,
    options?: DetectOptions & DescribeOptions,
  ): { keypoints: KeypointSet; descriptors: DescriptorMatrix | BinaryDescriptorSet } {
    const record = this._record(id);
    if (options === undefined && record.feature !== undefined) {
      return record.feature.result;
    }
    const input =
      options === undefined ? {} : assertOptionsObject(options);
    const key = stableKey(input);
    if (record.feature !== undefined && record.feature.key === key) {
      return record.feature.result;
    }
    const detectOptions = extractDetectOptions(input);
    const describeOptions = extractDescribeOptions(input);
    const detected = detectKeypoints(record.image, detectOptions);
    const described = describeKeypoints(record.image, detected, describeOptions);
    const result = {
      keypoints: described.keypoints,
      descriptors: described.descriptors,
    };
    record.feature = {
      key,
      options: sanitizeOptions(input),
      result,
    };
    record.featureVersion++;
    // New features invalidate downstream pair caches.
    const toDelete: string[] = [];
    for (const [cacheKey] of this._pairs) {
      const [a, b] = splitPairKey(cacheKey);
      if (a === id || b === id) {
        toDelete.push(cacheKey);
      }
    }
    for (const cacheKey of toDelete) {
      this._pairs.delete(cacheKey);
    }
    this._treeCache = undefined;
    this.touch();
    return result;
  }

  match(a: string, b: string, options: MatchOptions = {}): MatchSet {
    this._record(a);
    this._record(b);
    const input = assertOptionsObject(options);
    const key = stableKey(input);
    const pair = this._pair(a, b);
    if (pair.matches !== undefined && pair.matches.key === key) {
      return pair.matches.value;
    }
    const fa = this.features(a);
    const fb = this.features(b);
    const result = matchDescriptors(fa.descriptors, fb.descriptors, options);
    pair.matches = { key, value: result };
    pair.matchesKey = key;
    delete pair.geometry;
    delete pair.rectified;
    delete pair.disparity;
    this.touch();
    return result;
  }

  geometry(
    a: string,
    b: string,
    options: GeometryOptions,
  ): GeometryResult {
    this._record(a);
    this._record(b);
    const input = assertOptionsObject(options);
    const pair = this._pair(a, b);
    const key = stableKey(input);
    if (pair.geometry !== undefined && pair.geometry.key === key) {
      return pair.geometry.value;
    }
    const fa = this.features(a);
    const fb = this.features(b);
    let matches: MatchSet;
    if (pair.matches !== undefined) {
      matches = pair.matches.value;
    } else {
      matches = this.match(a, b);
    }
    const recordA = this._record(a);
    const recordB = this._record(b);
    const withIntrinsics: Record<string, unknown> = { ...input };
    if (
      withIntrinsics.intrinsics === undefined &&
      recordA.intrinsics !== undefined &&
      recordB.intrinsics !== undefined
    ) {
      withIntrinsics.intrinsics = [recordA.intrinsics, recordB.intrinsics];
    }
    const geometry = estimateGeometry(
      matches,
      fa.keypoints,
      fb.keypoints,
      withIntrinsics as unknown as GeometryOptions,
    );
    const threshold =
      typeof input.threshold === "number"
        ? input.threshold
        : input.model === "homography"
          ? 3
          : 1.5;
    pair.geometry = {
      key,
      value: geometry,
      options: withIntrinsics as unknown as GeometryOptions,
      threshold,
    };
    delete pair.rectified;
    delete pair.disparity;
    this.touch();
    return geometry;
  }

  rectify(
    a: string,
    b: string,
    options: RectifyOptions = {},
  ): RectifiedPair {
    this._record(a);
    this._record(b);
    const pair = this._pair(a, b);
    if (pair.geometry === undefined) {
      throw new RangeError(
        `geometry for pair (${a}, ${b}) must be estimated before rectification`,
      );
    }
    const input = assertOptionsObject(options);
    const key = `${pair.geometry.key}|${stableKey(input)}`;
    if (pair.rectified !== undefined && pair.rectified.key === key) {
      return pair.rectified.value;
    }
    const recordA = this._record(a);
    const recordB = this._record(b);
    const rectifyOptions: RectifyOptions = { ...input } as RectifyOptions;
    if (
      rectifyOptions.intrinsics === undefined &&
      recordA.intrinsics !== undefined &&
      recordB.intrinsics !== undefined
    ) {
      rectifyOptions.intrinsics = [recordA.intrinsics, recordB.intrinsics];
    }
    const result = rectify(
      recordA.image,
      recordB.image,
      pair.geometry.value,
      rectifyOptions,
    );
    pair.rectified = { key, value: result };
    delete pair.disparity;
    this.touch();
    return result;
  }

  rectified(
    a: string,
    b: string,
    options: RectifyOptions = {},
  ): RectifiedPair {
    return this.rectify(a, b, options);
  }

  disparity(
    a: string,
    b: string,
    options: StereoOptions = {},
  ): DisparityResult {
    this._record(a);
    this._record(b);
    const input = assertOptionsObject(options);
    const pair = this._pair(a, b);
    let leftImage: Raster;
    let rightImage: Raster;
    let rectifiedKey = "raw";
    if (pair.geometry !== undefined) {
      const rectified = this.rectify(a, b);
      leftImage = rectified.left;
      rightImage = rectified.right;
      rectifiedKey = pair.rectified?.key ?? "rectified";
    } else {
      leftImage = this._record(a).image;
      rightImage = this._record(b).image;
    }
    const key = `${rectifiedKey}|${stableKey(input)}`;
    if (pair.disparity !== undefined && pair.disparity.key === key) {
      return pair.disparity.value;
    }
    const result = computeDisparity(leftImage, rightImage, options);
    pair.disparity = { key, value: result };
    this.touch();
    return result;
  }

  retrieve(id: string, k: number): { id: string; score: number }[] {
    this._record(id);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0) {
      return [];
    }
    const views = this._views
      .toArray()
      .map(([, record]) => record)
      .sort((left, right) => left.id.localeCompare(right.id));
    if (views.length === 0) {
      return [];
    }
    const features = views.map((record) => ({
      record,
      result: this.features(record.id),
    }));
    const first = features[0]!.result.descriptors;
    for (const entry of features) {
      if (
        (first instanceof DescriptorMatrix) !==
        (entry.result.descriptors instanceof DescriptorMatrix)
      ) {
        throw new TypeError("all views must use the same descriptor kind");
      }
      if (first instanceof DescriptorMatrix) {
        if (
          (entry.result.descriptors as DescriptorMatrix).dimensions !==
          first.dimensions
        ) {
          throw new RangeError("all views must use the same descriptor dimension");
        }
      } else if (
        (entry.result.descriptors as BinaryDescriptorSet).bits !==
        (first as BinaryDescriptorSet).bits
      ) {
        throw new RangeError("all views must use the same descriptor bits");
      }
    }
    const cacheKey = views
      .map((record) => `${record.id}:${record.featureVersion}`)
      .join("|");
    if (
      this._treeCache === undefined ||
      this._treeCache.key !== cacheKey
    ) {
      let sample: DescriptorMatrix | BinaryDescriptorSet;
      if (first instanceof DescriptorMatrix) {
        let total = 0;
        for (const entry of features) {
          total += (entry.result.descriptors as DescriptorMatrix).size;
        }
        const combined = new DescriptorMatrix(first.dimensions, {
          capacity: Math.max(1, total),
        });
        for (const entry of features) {
          const matrix = entry.result.descriptors as DescriptorMatrix;
          for (let index = 0; index < matrix.size; index++) {
            combined.push(matrix.row(index));
          }
        }
        sample = combined;
      } else {
        let total = 0;
        for (const entry of features) {
          total += (entry.result.descriptors as BinaryDescriptorSet).size;
        }
        const combined = new BinaryDescriptorSet(first.bits, {
          capacity: Math.max(1, total),
        });
        for (const entry of features) {
          const binary = entry.result.descriptors as BinaryDescriptorSet;
          for (let index = 0; index < binary.size; index++) {
            combined.push(binary.row(index));
          }
        }
        sample = combined;
      }
      const metric = first instanceof DescriptorMatrix ? "l2" : "hamming";
      const tree = new VocabularyTree<string>({
        branching: 4,
        depth: 2,
        metric,
        seed: 0,
      });
      tree.train(sample, { iterations: 5 });
      for (const entry of features) {
        tree.addImage(entry.record.id, entry.result.descriptors);
      }
      this._treeCache = { key: cacheKey, tree };
    }
    const target = features.find((entry) => entry.record.id === id);
    if (target === undefined) {
      return [];
    }
    return this._treeCache.tree
      .query(target.result.descriptors, k)
      .map((entry) => ({ id: entry.id, score: entry.score }))
      .sort((left, right) => {
        if (right.score !== left.score) {
          return right.score - left.score;
        }
        if (left.id === id && right.id !== id) {
          return -1;
        }
        if (right.id === id && left.id !== id) {
          return 1;
        }
        return left.id.localeCompare(right.id);
      });
  }

  fuse(
    pairs: ReadonlyArray<readonly [string, string]>,
    options: FuseOptions = {},
  ): FuseResult {
    if (!Array.isArray(pairs) || pairs.length === 0) {
      throw new RangeError("pairs must be a non-empty array of view id pairs");
    }
    const input = assertOptionsObject(options);
    let explicitVoxelSize: number | undefined;
    if (input.voxelSize !== undefined) {
      explicitVoxelSize = assertPositiveNumber(input.voxelSize, "voxelSize");
    }
    let truncation: number | undefined;
    if (input.truncation !== undefined) {
      truncation = assertPositiveNumber(input.truncation, "truncation");
    }
    let baselineOption: number | undefined;
    if (input.baseline !== undefined) {
      baselineOption = assertPositiveNumber(input.baseline, "baseline");
    }
    const refine = input.refine === undefined ? true : assertBoolean(input.refine, "refine");

    interface PairDepth {
      a: string;
      b: string;
      pose: SE3;
      scaledPose: SE3;
      metricBaseline: number;
      rectified: RectifiedPair;
      disparity: DisparityResult;
      depth: Raster;
      focal: number;
      localCloud: PointCloud;
    }
    const pairDepths: PairDepth[] = [];
    const adjacency = new Map<string, Array<{ other: string; pose: SE3; forward: boolean }>>();
    for (const pairEntry of pairs) {
      if (
        !Array.isArray(pairEntry) ||
        pairEntry.length !== 2 ||
        typeof pairEntry[0] !== "string" ||
        typeof pairEntry[1] !== "string"
      ) {
        throw new TypeError("each pair must be a [leftId, rightId] tuple");
      }
      const a = pairEntry[0];
      const b = pairEntry[1];
      const recordA = this._record(a);
      const recordB = this._record(b);
      let cachedGeometry = this._pair(a, b).geometry;
      if (cachedGeometry === undefined) {
        try {
          this.geometry(a, b, { model: "essential", seed: 0 });
        } catch (error) {
          throw new RangeError(
            `fuse requires cached essential geometry for pair (${a}, ${b}): ${(error as Error).message}`,
          );
        }
        cachedGeometry = this._pair(a, b).geometry;
      }
      const geometry = cachedGeometry!.value;
      if (geometry.kind !== "essential" || geometry.pose === undefined) {
        throw new RangeError(
          `fuse requires an essential geometry pose for pair (${a}, ${b})`,
        );
      }
      const translation = geometry.pose.translation;
      const poseNorm = Math.hypot(
        translation[0],
        translation[1],
        translation[2],
      );
      const unitPose = Math.abs(poseNorm - 1) <= 1e-6;
      if (unitPose && baselineOption === undefined) {
        throw new RangeError(
          "fuse requires a baseline when pair translations have unknown scale",
        );
      }
      const scale = unitPose ? (baselineOption as number) : poseNorm;
      if (!(scale > 0) || !Number.isFinite(scale)) {
        throw new RangeError("fuse could not determine a metric baseline");
      }
      const scaledPose = new SE3(geometry.pose.rotation, [
        translation[0] * scale,
        translation[1] * scale,
        translation[2] * scale,
      ]);
      const rectified = this.rectify(a, b);
      if (
        rectified.cameraLeft === undefined ||
        rectified.cameraRight === undefined
      ) {
        throw new RangeError(
          "fuse requires calibrated rectification (intrinsics on both views)",
        );
      }
      let disparity: DisparityResult;
      const pairCache = this._pair(a, b);
      if (pairCache.disparity !== undefined) {
        disparity = pairCache.disparity.value;
      } else {
        disparity = computeDisparity(rectified.left, rectified.right, {});
        pairCache.disparity = {
          key: `${pairCache.rectified?.key ?? "rectified"}|{}`,
          value: disparity,
        };
      }
      const metricBaseline = scale;
      const depth = disparityToDepth(
        disparity.disparity,
        rectified.cameraLeft.fx,
        metricBaseline,
      );
      const localCloud = PointCloud.fromDepth(
        depth,
        rectified.cameraLeft,
      );
      const neighborEntry = { other: b, pose: scaledPose, forward: true };
      const listA = adjacency.get(a);
      if (listA === undefined) {
        adjacency.set(a, [neighborEntry]);
      } else {
        listA.push(neighborEntry);
      }
      const reverseEntry = { other: a, pose: scaledPose.inverse(), forward: false };
      const listB = adjacency.get(b);
      if (listB === undefined) {
        adjacency.set(b, [reverseEntry]);
      } else {
        listB.push(reverseEntry);
      }
      pairDepths.push({
        a,
        b,
        pose: geometry.pose,
        scaledPose,
        metricBaseline,
        rectified,
        disparity,
        depth,
        focal: rectified.cameraLeft.fx,
        localCloud,
      });
    }
    const poses = new Map<string, SE3>();
    const root = pairDepths[0]!.a;
    poses.set(root, SE3.identity());
    let changed = true;
    while (changed) {
      changed = false;
      for (const [id, neighbors] of adjacency) {
        const base = poses.get(id);
        if (base === undefined) {
          continue;
        }
        for (const neighbor of neighbors) {
          if (poses.has(neighbor.other)) {
            continue;
          }
          poses.set(neighbor.other, base.compose(neighbor.pose));
          changed = true;
        }
      }
    }
    for (const pair of pairDepths) {
      if (!poses.has(pair.a) || !poses.has(pair.b)) {
        throw new RangeError("fuse pose graph is disconnected");
      }
    }
    const depthSamples: number[] = [];
    for (const pair of pairDepths) {
      const stride = Math.max(1, Math.floor((pair.depth.width * pair.depth.height) / 4096));
      const data = pair.depth.data;
      for (let index = 0; index < data.length; index += stride) {
        const value = data[index] as number;
        if (Number.isFinite(value) && value > 0) {
          depthSamples.push(value);
        }
      }
    }
    const medianDepth = median(depthSamples);
    let voxelSize = explicitVoxelSize;
    if (voxelSize === undefined) {
      const reference = pairDepths[0]!;
      const focalBaseline = reference.focal * reference.metricBaseline;
      if (!Number.isFinite(medianDepth) || !(focalBaseline > 0)) {
        throw new RangeError("fuse has no valid depth samples to choose a voxel size");
      }
      voxelSize = (medianDepth * medianDepth) / focalBaseline;
      if (!(voxelSize > 0) || !Number.isFinite(voxelSize)) {
        voxelSize = 1;
      }
    }
    const resolvedTruncation = truncation ?? 4 * voxelSize;
    const volume = new TSDFVolume({
      voxelSize,
      truncation: resolvedTruncation,
      weighting: "depth-squared",
    });
    let accumulatedCloud: PointCloud | undefined;
    const registered: Array<{ pair: PairDepth; pose: SE3 }> = [];
    for (let index = 0; index < pairDepths.length; index++) {
      const pair = pairDepths[index] as PairDepth;
      const poseOfA = poses.get(pair.a) as SE3;
      let rectPose = poseOfA.compose(
        pair.rectified.originalLeftPose ?? SE3.identity(),
      );
      if (
        refine &&
        index > 0 &&
        accumulatedCloud !== undefined &&
        accumulatedCloud.size > 0 &&
        pair.localCloud.size > 0
      ) {
        try {
          const target = new RegistrationTarget(accumulatedCloud, {
            estimateNormals: { k: 10 },
          });
          const source = pair.localCloud.voxelDownsample(voxelSize);
          const result = icp(source, target, {
            method: "point-to-plane",
            initial: rectPose,
            maxCorrespondenceDistance: Math.max(
              resolvedTruncation * 4,
              voxelSize * 8,
            ),
            trim: 0.9,
            robust: { kernel: "huber", scale: voxelSize },
            schedule: [
              {
                voxelSize: voxelSize * 2,
                maxCorrespondenceDistance: Math.max(
                  resolvedTruncation * 8,
                  voxelSize * 16,
                ),
                maxIterations: 10,
              },
              {
                voxelSize,
                maxCorrespondenceDistance: Math.max(
                  resolvedTruncation * 4,
                  voxelSize * 8,
                ),
                maxIterations: 10,
              },
            ],
          });
          if (result.status === "converged") {
            rectPose = result.pose;
            const originalLeftPose = pair.rectified.originalLeftPose;
            if (originalLeftPose !== undefined) {
              poses.set(
                pair.a,
                rectPose.compose(originalLeftPose.inverse()),
              );
            }
          }
        } catch {
          // Keep the chained initial pose when ICP cannot refine a degenerate pair.
        }
      }
      volume.integrate(pair.depth, pair.rectified.cameraLeft as PinholeCamera, rectPose);
      registered.push({ pair, pose: rectPose });
      const transformed = pair.localCloud.transform(rectPose);
      if (accumulatedCloud === undefined) {
        accumulatedCloud = transformed;
      } else {
        try {
          accumulatedCloud = accumulatedCloud
            .concat(transformed)
            .voxelDownsample(voxelSize);
        } catch {
          accumulatedCloud = accumulatedCloud.concat(transformed);
        }
      }
    }
    const mesh = volume.extractMesh();
    return { mesh, volume, poses };
  }

  override clear(): void {
    this._views.clear();
    this._pairs.clear();
    this._treeCache = undefined;
    this._size = 0;
    this.touch();
  }

  override toArray(): SolverView[] {
    return this._views
      .toArray()
      .map(([, record]) => {
        const snapshot: SolverView = {
          id: record.id,
          image: record.image,
          intrinsics: record.intrinsics,
          keypoints: record.keypoints,
          descriptors: record.descriptors,
          featureOptions: record.featureOptions,
        };
        return snapshot;
      })
      .sort((left, right) => left.id.localeCompare(right.id));
  }

  override [Symbol.iterator](): IterableIterator<SolverView> {
    return this.snapshotIterator(this.toArray());
  }

  override validate(): true | string {
    const viewsStatus = this._views.validate();
    if (viewsStatus !== true) {
      return `views: ${viewsStatus}`;
    }
    if (this._views.size !== this._size) {
      return "size does not match the view table";
    }
    for (const [id, record] of this._views) {
      if (record.id !== id) {
        return `view key ${id} does not match its id`;
      }
      if (!(record.image instanceof Raster)) {
        return `view ${id} image is not a Raster`;
      }
      const imageStatus = record.image.validate();
      if (imageStatus !== true) {
        return `view ${id} image: ${imageStatus}`;
      }
      if (record.intrinsics !== undefined) {
        try {
          const camera = new PinholeCamera(record.intrinsics);
          const status = camera.validate();
          if (status !== true) {
            return `view ${id} intrinsics: ${status}`;
          }
        } catch (error) {
          return `view ${id} intrinsics: ${(error as Error).message}`;
        }
      }
      if (record.feature !== undefined) {
        const { keypoints, descriptors } = record.feature.result;
        const kpStatus = keypoints.validate();
        if (kpStatus !== true) {
          return `view ${id} keypoints: ${kpStatus}`;
        }
        const descStatus = descriptors.validate();
        if (descStatus !== true) {
          return `view ${id} descriptors: ${descStatus}`;
        }
        if (keypoints.size !== descriptors.size) {
          return `view ${id} keypoints and descriptors have different sizes`;
        }
      }
    }
    for (const [key, pair] of this._pairs) {
      const [a, b] = splitPairKey(key);
      if (!this._views.has(a) || !this._views.has(b)) {
        return `pair cache ${a}/${b} references a missing view`;
      }
      if (pair.matches !== undefined) {
        const matchesStatus = pair.matches.value.validate();
        if (matchesStatus !== true) {
          return `pair ${a}/${b} matches: ${matchesStatus}`;
        }
      }
      if (pair.geometry !== undefined) {
        const geometry = pair.geometry.value;
        if (geometry.model.length !== 9) {
          return `pair ${a}/${b} geometry model has the wrong length`;
        }
        for (let index = 0; index < 9; index++) {
          if (!Number.isFinite(geometry.model[index])) {
            return `pair ${a}/${b} geometry model is not finite`;
          }
        }
        if (geometry.matches !== undefined) {
          const matchesStatus = geometry.matches.validate();
          if (matchesStatus !== true) {
            return `pair ${a}/${b} geometry matches: ${matchesStatus}`;
          }
          if (geometry.inliers.universe !== geometry.matches.size) {
            return `pair ${a}/${b} inlier universe does not match the match count`;
          }
          const threshold = pair.geometry.threshold;
          let residualScale = 1;
          if (
            geometry.kind === "essential" &&
            geometry.intrinsics !== undefined
          ) {
            const left = new PinholeCamera(geometry.intrinsics[0]);
            const right = new PinholeCamera(geometry.intrinsics[1]);
            residualScale = Math.pow(
              left.fx * left.fy * right.fx * right.fy,
              0.25,
            );
          }
          const tolerance = (threshold / residualScale) ** 2;
          const recomputed = new Set<number>();
          for (let matchIndex = 0; matchIndex < geometry.matches.size; matchIndex++) {
            try {
              const residual = geometryResidual(geometry, matchIndex);
              if (
                Number.isFinite(residual) &&
                residual >= 0 &&
                residual <= tolerance
              ) {
                recomputed.add(matchIndex);
              }
            } catch (error) {
              return `pair ${a}/${b} geometry residual: ${(error as Error).message}`;
            }
          }
          if (recomputed.size !== geometry.inliers.size) {
            return `pair ${a}/${b} inlier count does not match the residuals`;
          }
          for (const index of geometry.inliers) {
            if (!recomputed.has(index)) {
              return `pair ${a}/${b} inlier ${index} does not match the residuals`;
            }
          }
          const ratio =
            geometry.matches.size === 0
              ? 0
              : geometry.inliers.size / geometry.matches.size;
          if (Math.abs(ratio - geometry.inlierRatio) > 1e-9) {
            return `pair ${a}/${b} inlier ratio is inconsistent`;
          }
        }
        if (geometry.pose !== undefined) {
          const poseStatus = geometry.pose.validate();
          if (poseStatus !== true) {
            return `pair ${a}/${b} pose: ${poseStatus}`;
          }
        }
      }
      if (pair.rectified !== undefined) {
        const rectified = pair.rectified.value;
        if (
          rectified.width !== rectified.left.width ||
          rectified.height !== rectified.left.height ||
          rectified.right.width !== rectified.left.width ||
          rectified.right.height !== rectified.left.height
        ) {
          return `pair ${a}/${b} rectified raster shape is inconsistent`;
        }
        if (
          rectified.validityLeft.width !== rectified.left.width ||
          rectified.validityLeft.height !== rectified.left.height
        ) {
          return `pair ${a}/${b} rectified validity mask shape is inconsistent`;
        }
      }
      if (pair.disparity !== undefined) {
        const leftView = this._views.get(a) as ViewRecord;
        const disparity = pair.disparity.value.disparity;
        if (
          disparity.width !== leftView.image.width ||
          disparity.height !== leftView.image.height ||
          disparity.channels !== 1 ||
          disparity.type !== "float32"
        ) {
          return `pair ${a}/${b} cached disparity shape is inconsistent`;
        }
      }
    }
    return true;
  }

  override serialize(): string {
    const views = this._views
      .toArray()
      .map(([, record]) => record)
      .sort((left, right) => left.id.localeCompare(right.id))
      .map((record) => {
        const item: Record<string, unknown> = {
          id: record.id,
          image: JSON.parse(record.image.serialize()) as unknown,
        };
        if (record.intrinsics !== undefined) {
          item.intrinsics = { ...record.intrinsics };
        }
        if (record.feature !== undefined) {
          item.featureKey = record.feature.key;
          item.featureOptions =
            record.feature.options === undefined
              ? undefined
              : sanitizeOptions(record.feature.options);
          item.keypoints = JSON.parse(
            record.feature.result.keypoints.serialize(),
          ) as unknown;
          const descriptors = record.feature.result.descriptors;
          item.descriptors = {
            kind:
              descriptors instanceof DescriptorMatrix ? "float" : "binary",
            data: JSON.parse(descriptors.serialize()) as unknown,
          };
        }
        return item;
      });
    const geometries = this._pairs
      .toArray()
      .filter(([, pair]) => pair.geometry !== undefined)
      .sort((left, right) => left[0].localeCompare(right[0]))
      .map(([, pair]) => {
        const [a, b] = splitPairKey(pair.key);
        return {
          a,
          b,
          key: pair.geometry!.key,
          options: sanitizeOptions(pair.geometry!.options),
          threshold: pair.geometry!.threshold,
          geometry: serializeGeometryResult(pair.geometry!.value),
        };
      });
    return serializeRecord("StereoVisionSolver", { views, geometries });
  }

  static deserialize(json: unknown): StereoVisionSolver {
    const record = parseSerialized(json, "StereoVisionSolver");
    const solver = new StereoVisionSolver();
    const rawViews = readArray(record, "views");
    for (let index = 0; index < rawViews.length; index++) {
      const raw = readObject(rawViews[index], `views[${index}]`);
      const id = readString(raw, "id");
      const image = deserializeRaster(raw.image);
      const intrinsics = readIntrinsics(raw.intrinsics);
      solver._views.set(id, new ViewRecord(id, image, intrinsics));
      const viewRecord = solver._views.get(id) as ViewRecord;
      if (raw.keypoints !== undefined && raw.descriptors !== undefined) {
        const descriptorsRecord = readObject(
          raw.descriptors,
          `views[${index}].descriptors`,
        );
        const kind = readString(descriptorsRecord, "kind");
        const descriptors =
          kind === "float"
            ? DescriptorMatrix.deserialize(descriptorsRecord.data)
            : kind === "binary"
              ? BinaryDescriptorSet.deserialize(descriptorsRecord.data)
              : (() => {
                  throw new TypeError("descriptor kind must be float or binary");
                })();
        const keypoints = KeypointSet.deserialize(raw.keypoints);
        viewRecord.feature = {
          key: typeof raw.featureKey === "string" ? raw.featureKey : "{}",
          options: raw.featureOptions,
          result: { keypoints, descriptors },
        };
        viewRecord.featureVersion = 1;
      }
    }
    solver._size = solver._views.size;
    const rawGeometries = readArray(record, "geometries");
    for (let index = 0; index < rawGeometries.length; index++) {
      const raw = readObject(rawGeometries[index], `geometries[${index}]`);
      const a = readString(raw, "a");
      const b = readString(raw, "b");
      if (!solver._views.has(a) || !solver._views.has(b)) {
        throw new TypeError("cached geometry references a missing view");
      }
      const geometry = deserializeGeometryResult(raw.geometry);
      const options =
        raw.options === undefined
          ? ({ model: geometry.kind } as GeometryOptions)
          : (raw.options as GeometryOptions);
      const threshold =
        typeof raw.threshold === "number"
          ? raw.threshold
          : geometry.kind === "homography"
            ? 3
            : 1.5;
      const pair = solver._pair(a, b);
      pair.geometry = {
        key: typeof raw.key === "string" ? raw.key : stableKey(options),
        value: geometry,
        options,
        threshold,
      };
    }
    const status = solver.validate();
    if (status !== true) {
      throw new TypeError(status);
    }
    return solver;
  }
}

