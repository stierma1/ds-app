import {
  DenseMatrix,
  LUFactorization,
} from "../../numeric/index.ts";
import { slidingExtremum2D } from "../../lists/index.ts";
import { resolveBorderMode } from "../../core/raster.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  Raster,
  ScaleSpacePyramid,
  describeKeypoints,
} from "../../vision/index.ts";
import type {
  DescribeOptions,
  DescriptorKind,
  ScaleSpaceOptions,
} from "../../vision/index.ts";
import type {
  FeatureOptions,
  ImageSignature,
  MatcherDescriptor,
} from "./types.ts";

export interface ResolvedFeatureOptions {
  maxDimension: number;
  maxKeypoints: number;
  contrastThreshold: number;
  edgeThreshold: number;
  suppression: "none" | "grid" | "adaptive";
  kind: DescriptorKind;
  seed: number;
  pyramid: ScaleSpaceOptions;
  describe: DescribeOptions;
}

const DESCRIPTOR_KINDS: readonly DescriptorKind[] = [
  "sift",
  "rootsift",
  "brief",
  "orb",
];

export function isFloatKind(kind: DescriptorKind): boolean {
  return kind === "sift" || kind === "rootsift";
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

export function assertPositiveInteger(value: unknown, name: string): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return integer;
}

export function assertNonNegativeInteger(
  value: unknown,
  name: string,
): number {
  const integer = assertIntegerValue(value, name);
  if (integer < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return integer;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function assertDescriptorKind(value: unknown, name: string): DescriptorKind {
  if (
    value !== "sift" &&
    value !== "rootsift" &&
    value !== "brief" &&
    value !== "orb"
  ) {
    throw new TypeError(
      `${name} must be 'sift', 'rootsift', 'brief', or 'orb'`,
    );
  }
  return value;
}

function resolveScaleSpaceOptions(value: unknown, name: string): ScaleSpaceOptions {
  const input = assertOptionsObject(value, name);
  const result: ScaleSpaceOptions = {};
  if (input.octaves !== undefined) {
    result.octaves = assertPositiveInteger(input.octaves, `${name}.octaves`);
  }
  if (input.scalesPerOctave !== undefined) {
    result.scalesPerOctave = assertPositiveInteger(
      input.scalesPerOctave,
      `${name}.scalesPerOctave`,
    );
  }
  if (input.sigma0 !== undefined) {
    const sigma0 = assertFiniteNumber(input.sigma0, `${name}.sigma0`);
    if (sigma0 <= 0) {
      throw new RangeError(`${name}.sigma0 must be positive`);
    }
    result.sigma0 = sigma0;
  }
  if (input.assumedBlur !== undefined) {
    const assumedBlur = assertFiniteNumber(
      input.assumedBlur,
      `${name}.assumedBlur`,
    );
    if (assumedBlur < 0) {
      throw new RangeError(`${name}.assumedBlur must be non-negative`);
    }
    result.assumedBlur = assumedBlur;
  }
  if (input.upsampleFirst !== undefined) {
    result.upsampleFirst = assertBoolean(
      input.upsampleFirst,
      `${name}.upsampleFirst`,
    );
  }
  if (input.border !== undefined) {
    result.border = resolveBorderMode(input.border);
  }
  if (input.dog !== undefined) {
    result.dog = assertBoolean(input.dog, `${name}.dog`);
  }
  return result;
}

function resolveDescribeOptionsValue(
  value: unknown,
  name: string,
): DescribeOptions {
  const input = assertOptionsObject(value, name);
  const result: DescribeOptions = {};
  if (input.kind !== undefined) {
    result.kind = assertDescriptorKind(input.kind, `${name}.kind`);
  }
  if (input.seed !== undefined) {
    result.seed = assertIntegerValue(input.seed, `${name}.seed`);
  }
  if (input.gridSize !== undefined) {
    result.gridSize = assertPositiveInteger(input.gridSize, `${name}.gridSize`);
  }
  if (input.bins !== undefined) {
    result.bins = assertPositiveInteger(input.bins, `${name}.bins`);
  }
  if (input.magnification !== undefined) {
    const value = assertFiniteNumber(input.magnification, `${name}.magnification`);
    if (value <= 0) {
      throw new RangeError(`${name}.magnification must be positive`);
    }
    result.magnification = value;
  }
  if (input.clip !== undefined) {
    const value = assertFiniteNumber(input.clip, `${name}.clip`);
    if (value <= 0) {
      throw new RangeError(`${name}.clip must be positive`);
    }
    result.clip = value;
  }
  if (input.patchSize !== undefined) {
    const value = assertPositiveInteger(input.patchSize, `${name}.patchSize`);
    if (value % 2 === 0) {
      throw new RangeError(`${name}.patchSize must be odd`);
    }
    result.patchSize = value;
  }
  if (input.bits !== undefined) {
    const value = assertPositiveInteger(input.bits, `${name}.bits`);
    if (value % 32 !== 0) {
      throw new RangeError(`${name}.bits must be a multiple of 32`);
    }
    result.bits = value;
  }
  if (input.border !== undefined) {
    result.border = resolveBorderMode(input.border);
  }
  if (input.pyramidOptions !== undefined) {
    result.pyramidOptions = resolveScaleSpaceOptions(
      input.pyramidOptions,
      `${name}.pyramidOptions`,
    );
  }
  if (input.pyramid !== undefined) {
    if (!(input.pyramid instanceof ScaleSpacePyramid)) {
      throw new TypeError(`${name}.pyramid must be a ScaleSpacePyramid`);
    }
    result.pyramid = input.pyramid;
  }
  if (input.assignOrientation !== undefined) {
    result.assignOrientation = assertBoolean(
      input.assignOrientation,
      `${name}.assignOrientation`,
    );
  }
  return result;
}

function resolvePyramidOptionsValue(
  value: unknown,
  fallback: ScaleSpaceOptions = {},
): ScaleSpaceOptions {
  const pyramid =
    value === undefined
      ? { ...fallback }
      : resolveScaleSpaceOptions(value, "pyramid");
  return { ...pyramid, dog: true };
}

export function resolveFeatureOptions(
  value: unknown = {},
  seedFallback = 0,
): ResolvedFeatureOptions {
  const input = assertOptionsObject(value === undefined ? {} : value);
  const maxDimension =
    input.maxDimension === undefined
      ? 1024
      : assertPositiveInteger(input.maxDimension, "maxDimension");
  const maxKeypoints =
    input.maxKeypoints === undefined
      ? 2000
      : assertNonNegativeInteger(input.maxKeypoints, "maxKeypoints");
  const contrastThreshold =
    input.contrastThreshold === undefined
      ? 0.04
      : assertFiniteNumber(input.contrastThreshold, "contrastThreshold");
  if (contrastThreshold < 0) {
    throw new RangeError("contrastThreshold must be non-negative");
  }
  const edgeThreshold =
    input.edgeThreshold === undefined
      ? 10
      : assertFiniteNumber(input.edgeThreshold, "edgeThreshold");
  if (edgeThreshold <= 0) {
    throw new RangeError("edgeThreshold must be positive");
  }
  const suppression =
    input.suppression === undefined ? "adaptive" : input.suppression;
  if (
    suppression !== "none" &&
    suppression !== "grid" &&
    suppression !== "adaptive"
  ) {
    throw new TypeError("suppression must be 'none', 'grid', or 'adaptive'");
  }
  const describe =
    input.describe === undefined
      ? {}
      : resolveDescribeOptionsValue(input.describe, "describe");
  const kind = assertDescriptorKind(
    input.kind === undefined
      ? (describe.kind ?? "rootsift")
      : input.kind,
    "kind",
  );
  const seed =
    input.seed === undefined
      ? assertIntegerValue(seedFallback, "seed")
      : assertIntegerValue(input.seed, "seed");
  const pyramid = resolvePyramidOptionsValue(input.pyramid);
  const resolvedDescribe: DescribeOptions = {
    ...describe,
    kind,
    seed: describe.seed === undefined ? seed : describe.seed,
  };
  delete resolvedDescribe.pyramid;
  return {
    maxDimension,
    maxKeypoints,
    contrastThreshold,
    edgeThreshold,
    suppression,
    kind,
    seed,
    pyramid,
    describe: resolvedDescribe,
  };
}

export function mergeFeatureOptions(
  base: FeatureOptions | undefined,
  override: FeatureOptions | undefined,
): FeatureOptions {
  const result: Record<string, unknown> = {};
  const assign = (source: FeatureOptions | undefined): void => {
    if (source === undefined) {
      return;
    }
    const input = assertOptionsObject(source);
    for (const key of Object.keys(input)) {
      const value = input[key];
      if (value === undefined) {
        continue;
      }
      if (
        (key === "describe" || key === "pyramid") &&
        isPlainObject(result[key]) &&
        isPlainObject(value)
      ) {
        result[key] = { ...(result[key] as Record<string, unknown>), ...value };
      } else {
        result[key] = value;
      }
    }
  };
  assign(base);
  assign(override);
  return result as FeatureOptions;
}

function readDog(
  pyramid: ScaleSpacePyramid,
  octave: number,
  layer: number,
  x: number,
  y: number,
): number {
  return pyramid.dog(octave, layer).get(x, y);
}

function solve3x3(
  h: Float64Array,
  b: ReadonlyArray<number>,
): [number, number, number] | undefined {
  try {
    const factorization = new LUFactorization(
      new DenseMatrix(3, 3, h),
      { tolerance: 1e-12 },
    );
    const solution = factorization.solve([b[0] as number, b[1] as number, b[2] as number]);
    const x = solution[0] as number;
    const y = solution[1] as number;
    const z = solution[2] as number;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return undefined;
    }
    return [x, y, z];
  } catch {
    return undefined;
  }
}

interface Candidate {
  x: number;
  y: number;
  layer: number;
  response: number;
  octave: number;
}

function derivative3d(
  pyramid: ScaleSpacePyramid,
  octave: number,
  l: number,
  x: number,
  y: number,
): {
  value: number;
  gradient: [number, number, number];
  hessian: Float64Array;
} {
  const center = readDog(pyramid, octave, l, x, y);
  const dxm = readDog(pyramid, octave, l, x - 1, y);
  const dxp = readDog(pyramid, octave, l, x + 1, y);
  const dym = readDog(pyramid, octave, l, x, y - 1);
  const dyp = readDog(pyramid, octave, l, x, y + 1);
  const dlm = readDog(pyramid, octave, l - 1, x, y);
  const dlp = readDog(pyramid, octave, l + 1, x, y);
  const dxym = readDog(pyramid, octave, l, x - 1, y - 1);
  const dxyp = readDog(pyramid, octave, l, x + 1, y + 1);
  const dxmyp = readDog(pyramid, octave, l, x - 1, y + 1);
  const dxpym = readDog(pyramid, octave, l, x + 1, y - 1);
  const dxlm = readDog(pyramid, octave, l - 1, x - 1, y);
  const dxlp = readDog(pyramid, octave, l - 1, x + 1, y);
  const dxlmp = readDog(pyramid, octave, l + 1, x - 1, y);
  const dxlpp = readDog(pyramid, octave, l + 1, x + 1, y);
  const dylm = readDog(pyramid, octave, l - 1, x, y - 1);
  const dylp = readDog(pyramid, octave, l - 1, x, y + 1);
  const dylmp = readDog(pyramid, octave, l + 1, x, y - 1);
  const dylpp = readDog(pyramid, octave, l + 1, x, y + 1);
  const dxx = dxp - 2 * center + dxm;
  const dyy = dyp - 2 * center + dym;
  const dll = dlp - 2 * center + dlm;
  const dxy = (dxyp - dxmyp + dxpym - dxym) / 4;
  const dxl = (dxlpp - dxlmp - dxlp + dxlm) / 4;
  const dyl = (dylpp - dylmp - dylp + dylm) / 4;
  return {
    value: center,
    gradient: [(dxp - dxm) / 2, (dyp - dym) / 2, (dlp - dlm) / 2],
    hessian: new Float64Array([dxx, dxy, dxl, dxy, dyy, dyl, dxl, dyl, dll]),
  };
}

function detectOnPyramid(
  image: Raster,
  pyramid: ScaleSpacePyramid,
  options: ResolvedFeatureOptions,
): KeypointSet {
  const scalesPerOctave = pyramid.scalesPerOctave;
  const dogLevels = pyramid.dogLevelsPerOctave;
  const threshold = options.contrastThreshold / scalesPerOctave;
  const edgeLimit = ((options.edgeThreshold + 1) ** 2) / options.edgeThreshold;
  const candidates: Candidate[] = [];
  if (options.maxKeypoints === 0) {
    return new KeypointSet();
  }

  for (let octave = 0; octave < pyramid.octaves; octave++) {
    const width = pyramid.dog(octave, 0).width;
    const height = pyramid.dog(octave, 0).height;
    if (width < 3 || height < 3 || dogLevels < 3) {
      continue;
    }
    const spatialMax: Raster[] = [];
    const spatialMin: Raster[] = [];
    for (let layer = 0; layer < dogLevels; layer++) {
      const dog = pyramid.dog(octave, layer);
      spatialMax.push(
        slidingExtremum2D(dog, 3, 3, "max", {
          border: "reflect101",
        }) as Raster,
      );
      spatialMin.push(
        slidingExtremum2D(dog, 3, 3, "min", {
          border: "reflect101",
        }) as Raster,
      );
    }
    const lastCandidateLayer = Math.min(scalesPerOctave, dogLevels - 2);
    for (let layer = 1; layer <= lastCandidateLayer; layer++) {
      const dog = pyramid.dog(octave, layer);
      const maxRaster = spatialMax[layer] as Raster;
      const minRaster = spatialMin[layer] as Raster;
      const previousMax = spatialMax[layer - 1] as Raster;
      const previousMin = spatialMin[layer - 1] as Raster;
      const nextMax = spatialMax[layer + 1] as Raster;
      const nextMin = spatialMin[layer + 1] as Raster;
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const value = dog.get(x, y);
          const isMaximum =
            value === maxRaster.get(x, y) &&
            value > previousMax.get(x, y) &&
            value > nextMax.get(x, y);
          const isMinimum =
            value === minRaster.get(x, y) &&
            value < previousMin.get(x, y) &&
            value < nextMin.get(x, y);
          if (!isMaximum && !isMinimum) {
            continue;
          }
          let xi = x;
          let yi = y;
          let li = layer;
          let offsetX = 0;
          let offsetY = 0;
          let offsetL = 0;
          let gradient: [number, number, number] = [0, 0, 0];
          let current = value;
          let converged = false;
          let failed = false;
          for (let iteration = 0; iteration < 5; iteration++) {
            if (
              xi < 1 ||
              yi < 1 ||
              li < 1 ||
              xi >= width - 1 ||
              yi >= height - 1 ||
              li >= dogLevels - 1
            ) {
              failed = true;
              break;
            }
            const derivative = derivative3d(pyramid, octave, li, xi, yi);
            const negGradient = [
              -derivative.gradient[0],
              -derivative.gradient[1],
              -derivative.gradient[2],
            ];
            const step = solve3x3(derivative.hessian, negGradient);
            if (step === undefined) {
              failed = true;
              break;
            }
            offsetX = step[0];
            offsetY = step[1];
            offsetL = step[2];
            gradient = derivative.gradient;
            current = derivative.value;
            const maxOffset = Math.max(
              Math.abs(offsetX),
              Math.abs(offsetY),
              Math.abs(offsetL),
            );
            if (maxOffset <= 0.5) {
              converged = true;
              break;
            }
            xi += Math.round(offsetX);
            yi += Math.round(offsetY);
            li += Math.round(offsetL);
          }
          if (failed || !converged) {
            continue;
          }
          const refinedX = xi + offsetX;
          const refinedY = yi + offsetY;
          const refinedLayer = li + offsetL;
          if (
            refinedX < 1 ||
            refinedY < 1 ||
            refinedX > width - 2 ||
            refinedY > height - 2 ||
            refinedLayer < 0.5 ||
            refinedLayer > dogLevels - 1.5
          ) {
            continue;
          }
          const dxHat =
            current +
            0.5 *
              (gradient[0] * offsetX +
                gradient[1] * offsetY +
                gradient[2] * offsetL);
          if (!Number.isFinite(dxHat) || Math.abs(dxHat) < threshold) {
            continue;
          }
          const curvature = derivative3d(pyramid, octave, li, xi, yi);
          const dxx = curvature.hessian[0] as number;
          const dxy = curvature.hessian[1] as number;
          const dyy = curvature.hessian[4] as number;
          const trace = dxx + dyy;
          const determinant = dxx * dyy - dxy * dxy;
          if (determinant <= 0 || (trace * trace) / determinant >= edgeLimit) {
            continue;
          }
          const layerIndex = Math.max(
            0,
            Math.min(pyramid.levelsPerOctave - 1, Math.round(refinedLayer)),
          );
          const [imageX, imageY] = pyramid.toImage(octave, refinedX, refinedY);
          if (
            !Number.isFinite(imageX) ||
            !Number.isFinite(imageY) ||
            imageX < 0 ||
            imageY < 0 ||
            imageX > image.width - 1 ||
            imageY > image.height - 1
          ) {
            continue;
          }
          candidates.push({
            x: imageX,
            y: imageY,
            layer: layerIndex,
            response: Math.abs(dxHat),
            octave,
          });
        }
      }
    }
  }

  const raw = new KeypointSet({ capacity: candidates.length });
  for (const candidate of candidates) {
    raw.push({
      x: candidate.x,
      y: candidate.y,
      scale: pyramid.sigma(candidate.octave, candidate.layer),
      orientation: Number.NaN,
      response: candidate.response,
      octave: candidate.octave,
      layer: candidate.layer,
    });
  }
  if (raw.size === 0) {
    return raw;
  }
  const limit = options.maxKeypoints;
  if (options.suppression === "adaptive") {
    return raw.select(raw.adaptiveSuppress(Math.min(limit, raw.size)));
  }
  if (options.suppression === "grid") {
    const cellSize = Math.max(
      1,
      Math.floor(Math.sqrt((image.width * image.height) / Math.max(1, limit))),
    );
    const selected = raw.gridSuppress(cellSize, 2);
    const order = Array.from(selected);
    order.sort((left, right) => {
      const rl = raw.response[left] as number;
      const rr = raw.response[right] as number;
      if (rl !== rr) {
        return rr - rl;
      }
      return left - right;
    });
    return raw.select(order.slice(0, limit));
  }
  return raw.select(raw.topK(limit));
}

function preprocess(image: Raster, maxDimension: number): Raster {
  let processed = image.channels > 1 ? image.toGray() : image;
  processed = processed.convert("float32");
  const longest = Math.max(processed.width, processed.height);
  if (longest > maxDimension) {
    const scale = maxDimension / longest;
    const width = Math.max(1, Math.round(processed.width * scale));
    const height = Math.max(1, Math.round(processed.height * scale));
    processed = processed.resize(width, height, { interpolation: "area" });
  }
  return processed;
}

export function extractImageSignature(
  image: Raster,
  options: FeatureOptions & { id?: string } = {},
): ImageSignature {
  if (!(image instanceof Raster)) {
    throw new TypeError("image must be a Raster");
  }
  const input = assertOptionsObject(options);
  let id = "image";
  if (input.id !== undefined) {
    if (typeof input.id !== "string") {
      throw new TypeError("id must be a string");
    }
    id = input.id;
  }
  const featureInput: Record<string, unknown> = {};
  for (const key of [
    "maxDimension",
    "maxKeypoints",
    "contrastThreshold",
    "edgeThreshold",
    "suppression",
    "kind",
    "seed",
    "pyramid",
    "describe",
  ]) {
    if (input[key] !== undefined) {
      featureInput[key] = input[key];
    }
  }
  const resolved = resolveFeatureOptions(featureInput);
  const processed = preprocess(image, resolved.maxDimension);
  const pyramid = new ScaleSpacePyramid(processed, resolved.pyramid);
  const rawKeypoints = detectOnPyramid(processed, pyramid, resolved);
  const described = describeKeypoints(processed, rawKeypoints, {
    ...resolved.describe,
    kind: resolved.kind,
    seed: resolved.describe.seed ?? resolved.seed,
    pyramid,
  });
  const descriptorSet = described.descriptors;
  const expectedFloat = isFloatKind(resolved.kind);
  if (
    (expectedFloat && !(descriptorSet instanceof DescriptorMatrix)) ||
    (!expectedFloat && !(descriptorSet instanceof BinaryDescriptorSet))
  ) {
    throw new TypeError("describeKeypoints returned the wrong descriptor kind");
  }
  if (described.keypoints.size !== descriptorSet.size) {
    throw new RangeError("keypoints and descriptors are not aligned");
  }
  return {
    id,
    width: processed.width,
    height: processed.height,
    kind: resolved.kind,
    keypoints: described.keypoints,
    descriptors: descriptorSet,
  };
}

function assertSignatureKeypointBounds(signature: ImageSignature): void {
  const { x, y, scale, orientation, response } = signature.keypoints;
  for (let index = 0; index < signature.keypoints.size; index++) {
    const px = x[index] as number;
    const py = y[index] as number;
    const s = scale[index] as number;
    const angle = orientation[index] as number;
    const r = response[index] as number;
    if (
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(s) ||
      !Number.isFinite(angle) ||
      !Number.isFinite(r)
    ) {
      throw new TypeError(`keypoint ${index} has a non-finite value`);
    }
    if (px < 0 || px > signature.width - 1 || py < 0 || py > signature.height - 1) {
      throw new RangeError(`keypoint ${index} lies outside the image bounds`);
    }
  }
}

export function validateSignature(
  signature: unknown,
  name = "signature",
): ImageSignature {
  if (!isPlainObject(signature)) {
    throw new TypeError(`${name} must be an object`);
  }
  const record = signature as Record<string, unknown>;
  if (typeof record.id !== "string") {
    throw new TypeError(`${name}.id must be a string`);
  }
  const width = assertPositiveInteger(record.width, `${name}.width`);
  const height = assertPositiveInteger(record.height, `${name}.height`);
  const kind = assertDescriptorKind(record.kind, `${name}.kind`);
  if (!(record.keypoints instanceof KeypointSet)) {
    throw new TypeError(`${name}.keypoints must be a KeypointSet`);
  }
  const keypoints = record.keypoints;
  const keypointStatus = keypoints.validate();
  if (keypointStatus !== true) {
    throw new TypeError(`${name}.keypoints is malformed: ${keypointStatus}`);
  }
  const descriptors = record.descriptors;
  const float = isFloatKind(kind);
  if (float) {
    if (!(descriptors instanceof DescriptorMatrix)) {
      throw new TypeError(
        `${name}.descriptors must be a DescriptorMatrix for kind '${kind}'`,
      );
    }
  } else if (!(descriptors instanceof BinaryDescriptorSet)) {
    throw new TypeError(
      `${name}.descriptors must be a BinaryDescriptorSet for kind '${kind}'`,
    );
  }
  const descriptorStatus = descriptors.validate();
  if (descriptorStatus !== true) {
    throw new TypeError(
      `${name}.descriptors is malformed: ${descriptorStatus}`,
    );
  }
  if (keypoints.size !== descriptors.size) {
    throw new TypeError(
      `${name} keypoint and descriptor row counts must match`,
    );
  }
  const result: ImageSignature = {
    id: record.id,
    width,
    height,
    kind,
    keypoints,
    descriptors,
  };
  assertSignatureKeypointBounds(result);
  return result;
}

function cloneKeypoints(source: KeypointSet): KeypointSet {
  const copy = new KeypointSet({ capacity: source.size });
  for (let index = 0; index < source.size; index++) {
    copy.push(source.get(index));
  }
  return copy;
}

function cloneDescriptors(source: MatcherDescriptor): MatcherDescriptor {
  const indices = new Array<number>(source.size);
  for (let index = 0; index < source.size; index++) {
    indices[index] = index;
  }
  if (source instanceof DescriptorMatrix) {
    return source.select(indices);
  }
  return source.select(indices);
}

export function cloneSignature(signature: ImageSignature): ImageSignature {
  return {
    id: signature.id,
    width: signature.width,
    height: signature.height,
    kind: signature.kind,
    keypoints: cloneKeypoints(signature.keypoints),
    descriptors: cloneDescriptors(signature.descriptors),
  };
}

export function sameDescriptorShape(
  a: MatcherDescriptor,
  b: MatcherDescriptor,
): boolean {
  if (a instanceof DescriptorMatrix && b instanceof DescriptorMatrix) {
    return a.dimensions === b.dimensions;
  }
  if (a instanceof BinaryDescriptorSet && b instanceof BinaryDescriptorSet) {
    return a.bits === b.bits;
  }
  return false;
}

export const FEATURE_OPTION_KEYS = [
  "maxDimension",
  "maxKeypoints",
  "contrastThreshold",
  "edgeThreshold",
  "suppression",
  "kind",
  "seed",
  "pyramid",
  "describe",
] as const;

export function isDescriptorKind(value: unknown): value is DescriptorKind {
  return DESCRIPTOR_KINDS.includes(value as DescriptorKind);
}
