import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
} from "../../core/index.ts";
import { slidingExtremum2D } from "../../lists/index.ts";
import { KeypointSet, Raster, ScaleSpacePyramid } from "../../vision/index.ts";
import type { Keypoint, ScaleSpaceOptions } from "../../vision/index.ts";
import type { DetectOptions } from "./types.ts";

interface ResolvedDetectOptions {
  maxKeypoints: number;
  contrastThreshold: number;
  edgeThreshold: number;
  suppression: "none" | "grid" | "adaptive";
  pyramid: ScaleSpaceOptions;
}

function assertOptionsObject(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("options must be an object");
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

function resolveDetectOptions(value: unknown): ResolvedDetectOptions {
  const input = assertOptionsObject(value);
  const maxKeypoints =
    input.maxKeypoints === undefined
      ? 4000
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
  const suppression = input.suppression === undefined ? "adaptive" : input.suppression;
  if (
    suppression !== "none" &&
    suppression !== "grid" &&
    suppression !== "adaptive"
  ) {
    throw new TypeError("suppression must be 'none', 'grid', or 'adaptive'");
  }
  let pyramid: ScaleSpaceOptions = {};
  if (input.pyramid !== undefined) {
    if (
      input.pyramid === null ||
      typeof input.pyramid !== "object" ||
      Array.isArray(input.pyramid)
    ) {
      throw new TypeError("pyramid must be an object");
    }
    pyramid = { ...(input.pyramid as ScaleSpaceOptions), dog: true };
  }
  return {
    maxKeypoints,
    contrastThreshold,
    edgeThreshold,
    suppression,
    pyramid: { ...pyramid, dog: true },
  };
}

function readDog(
  pyramid: ScaleSpacePyramid,
  octave: number,
  layer: number,
  x: number,
  y: number,
): number {
  const raster = pyramid.dog(octave, layer);
  return raster.get(x, y);
}

function solve3x3(
  h: Float64Array,
  b: ReadonlyArray<number>,
): [number, number, number] | undefined {
  const a = new Float64Array([h[0] as number, h[1] as number, h[2] as number]);
  const c = new Float64Array([h[3] as number, h[4] as number, h[5] as number]);
  const d = new Float64Array([h[6] as number, h[7] as number, h[8] as number]);
  const rhs = [b[0] as number, b[1] as number, b[2] as number];
  const rows: Float64Array[] = [a, c, d];
  for (let column = 0; column < 3; column++) {
    let pivotRow = column;
    let pivotMagnitude = Math.abs((rows[column] as Float64Array)[column] as number);
    for (let row = column + 1; row < 3; row++) {
      const magnitude = Math.abs((rows[row] as Float64Array)[column] as number);
      if (magnitude > pivotMagnitude) {
        pivotMagnitude = magnitude;
        pivotRow = row;
      }
    }
    if (pivotMagnitude <= 1e-12) {
      return undefined;
    }
    if (pivotRow !== column) {
      const tempRow = rows[column] as Float64Array;
      rows[column] = rows[pivotRow] as Float64Array;
      rows[pivotRow] = tempRow;
      const tempRhs = rhs[column] as number;
      rhs[column] = rhs[pivotRow] as number;
      rhs[pivotRow] = tempRhs;
    }
    const pivot = rows[column] as Float64Array;
    const divisor = pivot[column] as number;
    for (let row = column + 1; row < 3; row++) {
      const current = rows[row] as Float64Array;
      const factor = (current[column] as number) / divisor;
      if (factor === 0) {
        continue;
      }
      for (let k = column; k < 3; k++) {
        current[k] = (current[k] as number) - factor * (pivot[k] as number);
      }
      rhs[row] = (rhs[row] as number) - factor * (rhs[column] as number);
    }
  }
  const third = rows[2] as Float64Array;
  if (Math.abs(third[2] as number) <= 1e-12) {
    return undefined;
  }
  const z = (rhs[2] as number) / (third[2] as number);
  const second = rows[1] as Float64Array;
  const y =
    ((rhs[1] as number) - (second[2] as number) * z) /
    (second[1] as number);
  const first = rows[0] as Float64Array;
  const x =
    ((rhs[0] as number) -
      (first[1] as number) * y -
      (first[2] as number) * z) /
    (first[0] as number);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
    return undefined;
  }
  return [x, y, z];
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
): { value: number; gradient: [number, number, number]; hessian: Float64Array } {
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
  options: ResolvedDetectOptions,
): KeypointSet {
  const scalesPerOctave = pyramid.scalesPerOctave;
  const dogLevels = pyramid.dogLevelsPerOctave;
  const threshold = options.contrastThreshold / scalesPerOctave;
  const edgeLimit = ((options.edgeThreshold + 1) ** 2) / options.edgeThreshold;
  const candidates: Candidate[] = [];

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
        slidingExtremum2D(dog, 3, 3, "max", { border: "reflect101" }) as Raster,
      );
      spatialMin.push(
        slidingExtremum2D(dog, 3, 3, "min", { border: "reflect101" }) as Raster,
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
          if (determinant <= 0 || trace * trace / determinant >= edgeLimit) {
            continue;
          }
          const layerIndex = Math.max(
            0,
            Math.min(
              pyramid.levelsPerOctave - 1,
              Math.round(refinedLayer),
            ),
          );
          const sigma = pyramid.sigma(octave, layerIndex);
          const [imageX, imageY] = pyramid.toImage(
            octave,
            refinedX,
            refinedY,
          );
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
  if (raw.size === 0 || options.maxKeypoints === 0) {
    return new KeypointSet();
  }
  const limit = options.maxKeypoints;
  if (options.suppression === "adaptive") {
    const chosen = raw.adaptiveSuppress(Math.min(limit, raw.size));
    return raw.select(chosen);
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

/**
 * Detects scale-space extrema on a difference-of-Gaussians pyramid and returns
 * keypoints in input-image coordinates with their absolute scales and unassigned
 * orientations (NaN), ready for `describeKeypoints`.
 */
export function detectKeypoints(
  image: Raster,
  options: DetectOptions = {},
): KeypointSet {
  if (!(image instanceof Raster)) {
    throw new TypeError("image must be a Raster");
  }
  const resolved = resolveDetectOptions(options);
  const pyramid = new ScaleSpacePyramid(image, resolved.pyramid);
  return detectOnPyramid(image, pyramid, resolved);
}

function popcount32(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

function readGray(image: Raster): Float64Array {
  const values = new Float64Array(image.width * image.height);
  if (image.channels === 1) {
    for (let y = 0; y < image.height; y++) {
      for (let x = 0; x < image.width; x++) {
        values[y * image.width + x] = image.get(x, y, 0);
      }
    }
  } else {
    const gray = image.toGray();
    for (let y = 0; y < image.height; y++) {
      for (let x = 0; x < image.width; x++) {
        values[y * image.width + x] = gray.get(x, y, 0);
      }
    }
  }
  return values;
}

/**
 * Census transform of a raster. Each pixel packs its `comparisonWidth ×
 * comparisonHeight` neighbourhood comparisons into one or two 32-bit words
 * (LSB-first), excluding the centre pixel.
 */
export class CensusImage {
  readonly width: number;
  readonly height: number;
  readonly bits: number;
  readonly comparisonWidth: number;
  readonly comparisonHeight: number;
  readonly wordsPerPixel: number;
  readonly words: Uint32Array;

  constructor(image: Raster, width = 7, height = 9) {
    if (!(image instanceof Raster)) {
      throw new TypeError("image must be a Raster");
    }
    const comparisonWidth = assertPositiveInteger(width, "width");
    const comparisonHeight = assertPositiveInteger(height, "height");
    if (comparisonWidth % 2 === 0 || comparisonHeight % 2 === 0) {
      throw new RangeError("census width and height must be odd");
    }
    const bits = comparisonWidth * comparisonHeight - 1;
    if (bits < 1) {
      throw new RangeError("census window must have at least two pixels");
    }
    if (bits > 64) {
      throw new RangeError("census window must have at most 64 comparisons");
    }
    this.width = image.width;
    this.height = image.height;
    this.bits = bits;
    this.comparisonWidth = comparisonWidth;
    this.comparisonHeight = comparisonHeight;
    this.wordsPerPixel = bits <= 32 ? 1 : 2;
    this.words = new Uint32Array(this.width * this.height * this.wordsPerPixel);
    const gray = readGray(image);
    const radiusX = (comparisonWidth - 1) / 2;
    const radiusY = (comparisonHeight - 1) / 2;
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        const center = gray[y * this.width + x] as number;
        let bitIndex = 0;
        const base = (y * this.width + x) * this.wordsPerPixel;
        for (let dy = -radiusY; dy <= radiusY; dy++) {
          const ny = Math.max(0, Math.min(this.height - 1, y + dy));
          for (let dx = -radiusX; dx <= radiusX; dx++) {
            if (dx === 0 && dy === 0) {
              continue;
            }
            const nx = Math.max(0, Math.min(this.width - 1, x + dx));
            const neighbor = gray[ny * this.width + nx] as number;
            if (neighbor < center) {
              const word = bitIndex >>> 5;
              const bit = bitIndex & 31;
              this.words[base + word] =
                ((this.words[base + word] as number) | (1 << bit)) >>> 0;
            }
            bitIndex++;
          }
        }
      }
    }
  }

  get data(): Uint32Array {
    return this.words;
  }

  private _pixelIndex(x: number, y: number): number {
    if (
      typeof x !== "number" ||
      typeof y !== "number" ||
      !Number.isInteger(x) ||
      !Number.isInteger(y)
    ) {
      throw new TypeError("x and y must be integers");
    }
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) {
      throw new RangeError("coordinate is out of range");
    }
    return y * this.width + x;
  }

  at(x: number, y: number): Uint32Array {
    const pixel = this._pixelIndex(x, y);
    const start = pixel * this.wordsPerPixel;
    return this.words.slice(start, start + this.wordsPerPixel);
  }

  getWord(x: number, y: number, word = 0): number {
    if (!Number.isInteger(word)) {
      throw new TypeError("word must be an integer");
    }
    if (word < 0 || word >= this.wordsPerPixel) {
      throw new RangeError("word is out of range");
    }
    const pixel = this._pixelIndex(x, y);
    return this.words[pixel * this.wordsPerPixel + word] as number;
  }

  hamming(index: number, other: CensusImage, otherIndex: number): number {
    if (!(other instanceof CensusImage)) {
      throw new TypeError("other must be a CensusImage");
    }
    if (other.width !== this.width || other.height !== this.height) {
      throw new RangeError("census images must have the same size");
    }
    if (other.wordsPerPixel !== this.wordsPerPixel) {
      throw new RangeError("census images must use the same window");
    }
    if (!Number.isInteger(index) || !Number.isInteger(otherIndex)) {
      throw new TypeError("indices must be integers");
    }
    const count = this.width * this.height;
    if (index < 0 || index >= count || otherIndex < 0 || otherIndex >= count) {
      throw new RangeError("pixel index is out of range");
    }
    let distance = 0;
    const baseA = index * this.wordsPerPixel;
    const baseB = otherIndex * other.wordsPerPixel;
    for (let word = 0; word < this.wordsPerPixel; word++) {
      distance += popcount32(
        ((this.words[baseA + word] as number) ^
          (other.words[baseB + word] as number)) >>>
          0,
      );
    }
    return distance;
  }

  distance(index: number, other: CensusImage, otherIndex: number): number {
    return this.hamming(index, other, otherIndex);
  }

  hammingAt(
    x: number,
    y: number,
    other: CensusImage,
    otherX: number,
    otherY: number,
  ): number {
    return this.hamming(
      this._pixelIndex(x, y),
      other,
      other._pixelIndex(otherX, otherY),
    );
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this.height) || this.height < 1) {
      return "height must be a positive integer";
    }
    if (
      !Number.isInteger(this.comparisonWidth) ||
      this.comparisonWidth < 1 ||
      this.comparisonWidth % 2 === 0
    ) {
      return "comparisonWidth must be a positive odd integer";
    }
    if (
      !Number.isInteger(this.comparisonHeight) ||
      this.comparisonHeight < 1 ||
      this.comparisonHeight % 2 === 0
    ) {
      return "comparisonHeight must be a positive odd integer";
    }
    if (this.bits !== this.comparisonWidth * this.comparisonHeight - 1) {
      return "bits does not match the comparison window";
    }
    const expectedWords = this.bits <= 32 ? 1 : 2;
    if (this.wordsPerPixel !== expectedWords) {
      return "wordsPerPixel does not match bits";
    }
    if (!(this.words instanceof Uint32Array)) {
      return "words must be a Uint32Array";
    }
    if (this.words.length !== this.width * this.height * this.wordsPerPixel) {
      return "words has the wrong length";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CensusImage", {
      width: this.width,
      height: this.height,
      comparisonWidth: this.comparisonWidth,
      comparisonHeight: this.comparisonHeight,
      words: Array.from(this.words),
    });
  }

  static deserialize(json: unknown): CensusImage {
    const record = parseSerialized(json, "CensusImage");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const comparisonWidth = readInteger(record, "comparisonWidth");
    const comparisonHeight = readInteger(record, "comparisonHeight");
    const rawWords = readArray(record, "words");
    const bits = comparisonWidth * comparisonHeight - 1;
    const wordsPerPixel = bits <= 32 ? 1 : 2;
    if (rawWords.length !== width * height * wordsPerPixel) {
      throw new TypeError("census words length is wrong");
    }
    const instance = Object.create(CensusImage.prototype) as CensusImage;
    const target = instance as unknown as {
      width: number;
      height: number;
      bits: number;
      comparisonWidth: number;
      comparisonHeight: number;
      wordsPerPixel: number;
      words: Uint32Array;
    };
    target.width = width;
    target.height = height;
    target.bits = bits;
    target.comparisonWidth = comparisonWidth;
    target.comparisonHeight = comparisonHeight;
    target.wordsPerPixel = wordsPerPixel;
    target.words = new Uint32Array(rawWords.length);
    for (let index = 0; index < rawWords.length; index++) {
      const value = readNumberValue(rawWords[index], `words[${index}]`);
      if (!Number.isInteger(value) || value < 0 || value > 0xffff_ffff) {
        throw new TypeError(`words[${index}] must be a uint32`);
      }
      target.words[index] = value;
    }
    if (instance.validate() !== true) {
      throw new TypeError("serialized census image is malformed");
    }
    return instance;
  }
}

export function censusTransform(
  image: Raster,
  width?: number,
  height?: number,
): CensusImage {
  if (!(image instanceof Raster)) {
    throw new TypeError("image must be a Raster");
  }
  const resolvedWidth = width === undefined ? 7 : width;
  const resolvedHeight =
    height === undefined ? (width === undefined ? 9 : resolvedWidth) : height;
  return new CensusImage(image, resolvedWidth, resolvedHeight);
}
