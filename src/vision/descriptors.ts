import { SeededRandom } from "../core/index.ts";
import {
  assertPositiveInteger,
  resolveBorderIndex,
  resolveBorderMode,
  type BorderMode,
} from "../core/raster.ts";
import { Raster } from "./raster.ts";
import { ScaleSpacePyramid, type ScaleSpaceOptions } from "./scale-space.ts";
import {
  BinaryDescriptorSet,
  DescriptorMatrix,
  KeypointSet,
  type Keypoint,
} from "./features.ts";

export type DescriptorKind = "sift" | "rootsift" | "brief" | "orb";

export interface DescribeOptions {
  kind?: DescriptorKind;
  seed?: number;
  gridSize?: number;
  bins?: number;
  magnification?: number;
  clip?: number;
  patchSize?: number;
  bits?: number;
  border?: BorderMode;
  pyramid?: ScaleSpacePyramid;
  pyramidOptions?: ScaleSpaceOptions;
  assignOrientation?: boolean;
}

export interface DescribeResult {
  keypoints: KeypointSet;
  descriptors: DescriptorMatrix | BinaryDescriptorSet;
}

interface ResolvedDescribeOptions {
  kind: DescriptorKind;
  seed: number;
  gridSize: number;
  bins: number;
  magnification: number;
  clip: number;
  patchSize: number;
  bits: number;
  border: BorderMode;
  pyramid: ScaleSpacePyramid | undefined;
  pyramidOptions: ScaleSpaceOptions | undefined;
  assignOrientation: boolean;
}

interface Field {
  width: number;
  height: number;
  data: ArrayLike<number>;
  offset: number;
  rowStride: number;
  pixelStride: number;
}

interface GradientField {
  gx: Field;
  gy: Field;
}

interface LevelLocation {
  octave: number;
  layer: number;
  x: number;
  y: number;
  sigma: number;
}

interface BriefPair {
  ax: number;
  ay: number;
  bx: number;
  by: number;
}

const ORIENTATION_BINS = 36;
const DEFAULT_SEED = 0;
const ORB_PATTERN_SEED = 0x4f5242;

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
  }
  return value as Record<string, unknown>;
}

function assertBoolean(value: unknown, name: string): boolean {
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function assertSeed(value: unknown): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("seed must be an integer");
  }
  return value;
}

function resolveDescribeOptions(
  value: unknown,
): ResolvedDescribeOptions {
  const input = assertOptionsObject(value);
  const kind = input.kind === undefined ? "sift" : input.kind;
  if (
    kind !== "sift" &&
    kind !== "rootsift" &&
    kind !== "brief" &&
    kind !== "orb"
  ) {
    throw new TypeError(
      "kind must be 'sift', 'rootsift', 'brief', or 'orb'",
    );
  }
  const gridSize =
    input.gridSize === undefined
      ? 4
      : assertPositiveInteger(input.gridSize, "gridSize");
  const bins =
    input.bins === undefined ? 8 : assertPositiveInteger(input.bins, "bins");
  const magnification =
    input.magnification === undefined
      ? 3
      : assertFiniteNumber(input.magnification, "magnification");
  if (magnification <= 0) {
    throw new RangeError("magnification must be positive");
  }
  const clip =
    input.clip === undefined ? 0.2 : assertFiniteNumber(input.clip, "clip");
  if (clip <= 0) {
    throw new RangeError("clip must be positive");
  }
  const patchSize =
    input.patchSize === undefined
      ? 31
      : assertPositiveInteger(input.patchSize, "patchSize");
  if (patchSize % 2 === 0) {
    throw new RangeError("patchSize must be odd");
  }
  const bits =
    input.bits === undefined
      ? 256
      : assertPositiveInteger(input.bits, "bits");
  if (bits % 32 !== 0) {
    throw new RangeError("bits must be a multiple of 32");
  }
  const seed =
    input.seed === undefined ? DEFAULT_SEED : assertSeed(input.seed);
  const border = resolveBorderMode(input.border);
  let pyramid: ScaleSpacePyramid | undefined;
  if (input.pyramid !== undefined) {
    if (!(input.pyramid instanceof ScaleSpacePyramid)) {
      throw new TypeError("pyramid must be a ScaleSpacePyramid");
    }
    pyramid = input.pyramid;
  }
  let pyramidOptions: ScaleSpaceOptions | undefined;
  if (input.pyramidOptions !== undefined) {
    assertOptionsObject(input.pyramidOptions);
    pyramidOptions = input.pyramidOptions as ScaleSpaceOptions;
  }
  const assignOrientation =
    input.assignOrientation === undefined
      ? true
      : assertBoolean(input.assignOrientation, "assignOrientation");
  return {
    kind,
    seed,
    gridSize,
    bins,
    magnification,
    clip,
    patchSize,
    bits,
    border,
    pyramid,
    pyramidOptions,
    assignOrientation,
  };
}

function normalizeAngle(angle: number): number {
  const twoPi = 2 * Math.PI;
  let result = angle % twoPi;
  if (result >= Math.PI) {
    result -= twoPi;
  }
  if (result < -Math.PI) {
    result += twoPi;
  }
  if (result >= Math.PI) {
    result -= twoPi;
  }
  return result === 0 ? 0 : result;
}

function fieldFromRaster(raster: Raster): Field {
  return {
    width: raster.width,
    height: raster.height,
    data: raster.data,
    offset: raster.offset,
    rowStride: raster.rowStride,
    pixelStride: raster.pixelStride,
  };
}

function fieldAt(field: Field, x: number, y: number, border: BorderMode): number {
  if (
    border === "constant" &&
    (x < 0 || y < 0 || x >= field.width || y >= field.height)
  ) {
    return 0;
  }
  const rx = resolveBorderIndex(x, field.width, border);
  const ry = resolveBorderIndex(y, field.height, border);
  return field.data[
    field.offset + ry * field.rowStride + rx * field.pixelStride
  ] as number;
}

function sampleField(
  field: Field,
  x: number,
  y: number,
  border: BorderMode,
): number {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  if (fx === 0 && fy === 0) {
    return fieldAt(field, x0, y0, border);
  }
  const v00 = fieldAt(field, x0, y0, border);
  const v10 = fieldAt(field, x0 + 1, y0, border);
  const v01 = fieldAt(field, x0, y0 + 1, border);
  const v11 = fieldAt(field, x0 + 1, y0 + 1, border);
  const top = v00 * (1 - fx) + v10 * fx;
  const bottom = v01 * (1 - fx) + v11 * fx;
  return top * (1 - fy) + bottom * fy;
}

class DescriptorContext {
  readonly pyramid: ScaleSpacePyramid;
  readonly border: BorderMode;
  private readonly _fields = new Map<string, Field>();
  private readonly _gradients = new Map<string, GradientField>();

  constructor(pyramid: ScaleSpacePyramid, border: BorderMode) {
    this.pyramid = pyramid;
    this.border = border;
  }

  field(octave: number, layer: number): Field {
    const key = `${octave}:${layer}`;
    let field = this._fields.get(key);
    if (field === undefined) {
      field = fieldFromRaster(this.pyramid.level(octave, layer));
      this._fields.set(key, field);
    }
    return field;
  }

  gradients(octave: number, layer: number): GradientField {
    const key = `${octave}:${layer}`;
    let gradient = this._gradients.get(key);
    if (gradient === undefined) {
      const plane = this.field(octave, layer);
      const width = plane.width;
      const height = plane.height;
      const gxData = new Float64Array(width * height);
      const gyData = new Float64Array(width * height);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const gx =
            (fieldAt(plane, x + 1, y, this.border) -
              fieldAt(plane, x - 1, y, this.border)) /
            2;
          const gy =
            (fieldAt(plane, x, y + 1, this.border) -
              fieldAt(plane, x, y - 1, this.border)) /
            2;
          const index = y * width + x;
          gxData[index] = gx;
          gyData[index] = gy;
        }
      }
      gradient = {
        gx: {
          width,
          height,
          data: gxData,
          offset: 0,
          rowStride: width,
          pixelStride: 1,
        },
        gy: {
          width,
          height,
          data: gyData,
          offset: 0,
          rowStride: width,
          pixelStride: 1,
        },
      };
      this._gradients.set(key, gradient);
    }
    return gradient;
  }
}

function resolveLevelLocation(
  context: DescriptorContext,
  keypoint: Keypoint,
): LevelLocation {
  if (!(keypoint.scale > 0)) {
    throw new RangeError("keypoint scale must be positive");
  }
  context.field(keypoint.octave, keypoint.layer);
  const [x, y] = context.pyramid.fromImage(
    keypoint.octave,
    keypoint.x,
    keypoint.y,
  );
  const sigma = keypoint.scale / context.pyramid.octaveScale(keypoint.octave);
  return {
    octave: keypoint.octave,
    layer: keypoint.layer,
    x,
    y,
    sigma,
  };
}

function smoothOrientationHistogram(histogram: Float64Array): Float64Array {
  const weights = [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16];
  const count = histogram.length;
  const smoothed = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    let sum = 0;
    for (let offset = -2; offset <= 2; offset++) {
      const wrapped = ((index + offset) % count + count) % count;
      sum += (histogram[wrapped] as number) * (weights[offset + 2] as number);
    }
    smoothed[index] = sum;
  }
  return smoothed;
}

function assignOrientations(
  context: DescriptorContext,
  level: LevelLocation,
): number[] {
  const { gx, gy } = context.gradients(level.octave, level.layer);
  const windowSigma = 1.5 * level.sigma;
  const radius = Math.max(1, Math.ceil(3 * windowSigma));
  const denominator = 2 * windowSigma * windowSigma;
  const binWidth = (2 * Math.PI) / ORIENTATION_BINS;
  const histogram = new Float64Array(ORIENTATION_BINS);
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const x = level.x + dx;
      const y = level.y + dy;
      const gxv = sampleField(gx, x, y, context.border);
      const gyv = sampleField(gy, x, y, context.border);
      const magnitude = Math.hypot(gxv, gyv);
      if (magnitude === 0) {
        continue;
      }
      const weight =
        magnitude * Math.exp(-(dx * dx + dy * dy) / denominator);
      let angle = Math.atan2(gyv, gxv);
      if (angle < 0) {
        angle += 2 * Math.PI;
      }
      const bin = Math.round(angle / binWidth) % ORIENTATION_BINS;
      histogram[bin] = (histogram[bin] as number) + weight;
    }
  }
  const smoothed = smoothOrientationHistogram(histogram);
  let maximum = 0;
  for (let index = 0; index < ORIENTATION_BINS; index++) {
    const value = smoothed[index] as number;
    if (value > maximum) {
      maximum = value;
    }
  }
  if (!(maximum > 0)) {
    return [0];
  }
  const threshold = 0.8 * maximum;
  const peaks: { bin: number; strength: number; angle: number }[] = [];
  for (let index = 0; index < ORIENTATION_BINS; index++) {
    const value = smoothed[index] as number;
    if (value < threshold) {
      continue;
    }
    const previous =
      smoothed[(index + ORIENTATION_BINS - 1) % ORIENTATION_BINS] as number;
    const next = smoothed[(index + 1) % ORIENTATION_BINS] as number;
    if (!(value > previous && value >= next)) {
      continue;
    }
    const curvature = previous - 2 * value + next;
    let offset = curvature === 0 ? 0 : (0.5 * (previous - next)) / curvature;
    if (offset > 0.5) {
      offset = 0.5;
    } else if (offset < -0.5) {
      offset = -0.5;
    }
    peaks.push({
      bin: index,
      strength: value,
      angle: normalizeAngle((index + offset) * binWidth),
    });
  }
  if (peaks.length === 0) {
    let best = 0;
    for (let index = 1; index < ORIENTATION_BINS; index++) {
      if (
        (smoothed[index] as number) > (smoothed[best] as number)
      ) {
        best = index;
      }
    }
    peaks.push({
      bin: best,
      strength: smoothed[best] as number,
      angle: normalizeAngle(best * binWidth),
    });
  }
  peaks.sort(
    (a, b) => b.strength - a.strength || a.bin - b.bin,
  );
  return peaks.map((peak) => peak.angle);
}

function computeSiftDescriptor(
  context: DescriptorContext,
  level: LevelLocation,
  orientation: number,
  options: ResolvedDescribeOptions,
): Float64Array {
  const { gx, gy } = context.gradients(level.octave, level.layer);
  const gridSize = options.gridSize;
  const bins = options.bins;
  const dimensions = gridSize * gridSize * bins;
  const histogram = new Float64Array(dimensions);
  const cellWidth = options.magnification * level.sigma;
  const halfWidth = 0.5 * gridSize * cellWidth;
  const radius = Math.ceil(Math.SQRT2 * halfWidth);
  const gaussianDenominator = 2 * halfWidth * halfWidth;
  const cos = Math.cos(orientation);
  const sin = Math.sin(orientation);
  const centerOffset = (gridSize - 1) / 2;
  const binsPerRadian = bins / (2 * Math.PI);
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const rx = cos * dx + sin * dy;
      const ry = -sin * dx + cos * dy;
      const gridX = rx / cellWidth + centerOffset;
      const gridY = ry / cellWidth + centerOffset;
      if (
        gridX < -0.5 ||
        gridX > gridSize - 0.5 ||
        gridY < -0.5 ||
        gridY > gridSize - 0.5
      ) {
        continue;
      }
      const gxv = sampleField(gx, level.x + dx, level.y + dy, context.border);
      const gyv = sampleField(gy, level.x + dx, level.y + dy, context.border);
      const magnitude = Math.hypot(gxv, gyv);
      if (magnitude === 0) {
        continue;
      }
      const gaussianWeight = Math.exp(
        -(rx * rx + ry * ry) / gaussianDenominator,
      );
      let angle = Math.atan2(gyv, gxv) - orientation;
      angle %= 2 * Math.PI;
      if (angle < 0) {
        angle += 2 * Math.PI;
      }
      const orientationCoordinate = angle * binsPerRadian;
      const orientationBase = Math.floor(orientationCoordinate);
      const orientationFraction = orientationCoordinate - orientationBase;
      const bin0 =
        ((orientationBase % bins) + bins) % bins;
      const bin1 = (bin0 + 1) % bins;
      const baseX = Math.floor(gridX);
      const fractionX = gridX - baseX;
      const baseY = Math.floor(gridY);
      const fractionY = gridY - baseY;
      const weighted = magnitude * gaussianWeight;
      for (let ix = 0; ix < 2; ix++) {
        const cellX = baseX + ix;
        if (cellX < 0 || cellX >= gridSize) {
          continue;
        }
        const weightX = ix === 0 ? 1 - fractionX : fractionX;
        if (weightX === 0) {
          continue;
        }
        for (let iy = 0; iy < 2; iy++) {
          const cellY = baseY + iy;
          if (cellY < 0 || cellY >= gridSize) {
            continue;
          }
          const weightY = iy === 0 ? 1 - fractionY : fractionY;
          if (weightY === 0) {
            continue;
          }
          const baseIndex = (cellY * gridSize + cellX) * bins;
          const weight = weighted * weightX * weightY;
          if (orientationFraction === 0) {
            histogram[baseIndex + bin0] =
              (histogram[baseIndex + bin0] as number) + weight;
          } else {
            histogram[baseIndex + bin0] =
              (histogram[baseIndex + bin0] as number) +
              weight * (1 - orientationFraction);
            histogram[baseIndex + bin1] =
              (histogram[baseIndex + bin1] as number) +
              weight * orientationFraction;
          }
        }
      }
    }
  }
  let sumSquares = 0;
  for (let index = 0; index < dimensions; index++) {
    const value = histogram[index] as number;
    sumSquares += value * value;
  }
  let norm = Math.sqrt(sumSquares);
  if (norm === 0) {
    return histogram;
  }
  for (let index = 0; index < dimensions; index++) {
    const value = (histogram[index] as number) / norm;
    histogram[index] =
      value > options.clip ? options.clip : value;
  }
  sumSquares = 0;
  for (let index = 0; index < dimensions; index++) {
    const value = histogram[index] as number;
    sumSquares += value * value;
  }
  norm = Math.sqrt(sumSquares);
  if (norm === 0) {
    return histogram;
  }
  for (let index = 0; index < dimensions; index++) {
    histogram[index] = (histogram[index] as number) / norm;
  }
  if (options.kind === "rootsift") {
    let sum = 0;
    for (let index = 0; index < dimensions; index++) {
      sum += Math.abs(histogram[index] as number);
    }
    if (sum === 0) {
      return new Float64Array(dimensions);
    }
    for (let index = 0; index < dimensions; index++) {
      const value = histogram[index] as number;
      histogram[index] = Math.sqrt(value / sum);
    }
  }
  return histogram;
}

function gaussianCoordinate(source: SeededRandom, sigma: number, radius: number): number {
  const u1 = Math.max(source.next(), Number.MIN_VALUE);
  const u2 = source.next();
  const radial = sigma * Math.sqrt(-2 * Math.log(u1));
  let value = radial * Math.cos(2 * Math.PI * u2);
  if (value > radius) {
    value = radius;
  } else if (value < -radius) {
    value = -radius;
  }
  return Math.round(value);
}

function generateBriefPairs(
  bits: number,
  patchSize: number,
  seed: number,
): BriefPair[] {
  const source = new SeededRandom(seed);
  const radius = (patchSize - 1) / 2;
  const sigma = patchSize / 5;
  const pairs = new Array<BriefPair>(bits);
  for (let index = 0; index < bits; index++) {
    let pair: BriefPair;
    let attempts = 0;
    do {
      pair = {
        ax: gaussianCoordinate(source, sigma, radius),
        ay: gaussianCoordinate(source, sigma, radius),
        bx: gaussianCoordinate(source, sigma, radius),
        by: gaussianCoordinate(source, sigma, radius),
      };
      attempts++;
    } while (
      attempts < 8 &&
      pair.ax === pair.bx &&
      pair.ay === pair.by
    );
    pairs[index] = pair;
  }
  return pairs;
}

function computeBriefWords(
  context: DescriptorContext,
  level: LevelLocation,
  orientation: number,
  pairs: BriefPair[],
): Uint32Array {
  const plane = context.field(level.octave, level.layer);
  const words = new Uint32Array(pairs.length / 32);
  const cos = Math.cos(orientation);
  const sin = Math.sin(orientation);
  for (let index = 0; index < pairs.length; index++) {
    const pair = pairs[index] as BriefPair;
    const firstX = level.x + cos * pair.ax - sin * pair.ay;
    const firstY = level.y + sin * pair.ax + cos * pair.ay;
    const secondX = level.x + cos * pair.bx - sin * pair.by;
    const secondY = level.y + sin * pair.bx + cos * pair.by;
    const first = sampleField(plane, firstX, firstY, context.border);
    const second = sampleField(plane, secondX, secondY, context.border);
    if (first < second) {
      const word = index >>> 5;
      const bit = index & 31;
      words[word] = ((words[word] as number) | (1 << bit)) >>> 0;
    }
  }
  return words;
}

export function describeKeypoints(
  image: Raster,
  keypoints: KeypointSet,
  options: DescribeOptions = {},
): DescribeResult {
  if (!(image instanceof Raster)) {
    throw new TypeError("image must be a Raster");
  }
  if (!(keypoints instanceof KeypointSet)) {
    throw new TypeError("keypoints must be a KeypointSet");
  }
  const resolved = resolveDescribeOptions(options);
  const pyramid =
    resolved.pyramid ??
    new ScaleSpacePyramid(image, resolved.pyramidOptions ?? {});
  const context = new DescriptorContext(pyramid, resolved.border);
  const outputKeypoints = new KeypointSet({
    capacity: Math.max(1, keypoints.size),
  });
  if (resolved.kind === "brief" || resolved.kind === "orb") {
    const descriptors = new BinaryDescriptorSet(resolved.bits, {
      capacity: keypoints.size,
    });
    const pairSeed =
      resolved.kind === "orb" ? ORB_PATTERN_SEED : resolved.seed;
    const pairs = generateBriefPairs(
      resolved.bits,
      resolved.patchSize,
      pairSeed,
    );
    for (let index = 0; index < keypoints.size; index++) {
      const original = keypoints.get(index);
      const level = resolveLevelLocation(context, original);
      let orientations: number[];
      if (Number.isNaN(original.orientation)) {
        orientations = resolved.assignOrientation
          ? assignOrientations(context, level)
          : [0];
      } else {
        orientations = [original.orientation];
      }
      for (const orientation of orientations) {
        outputKeypoints.push({ ...original, orientation });
        descriptors.push(
          computeBriefWords(context, level, orientation, pairs),
        );
      }
    }
    return { keypoints: outputKeypoints, descriptors };
  }
  const dimensions = resolved.gridSize * resolved.gridSize * resolved.bins;
  const descriptors = new DescriptorMatrix(dimensions, {
    capacity: keypoints.size,
  });
  for (let index = 0; index < keypoints.size; index++) {
    const original = keypoints.get(index);
    const level = resolveLevelLocation(context, original);
    let orientations: number[];
    if (Number.isNaN(original.orientation)) {
      orientations = resolved.assignOrientation
        ? assignOrientations(context, level)
        : [0];
    } else {
      orientations = [original.orientation];
    }
    for (const orientation of orientations) {
      outputKeypoints.push({ ...original, orientation });
      descriptors.push(
        computeSiftDescriptor(context, level, orientation, resolved),
      );
    }
  }
  return { keypoints: outputKeypoints, descriptors };
}
