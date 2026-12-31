import { SparseTable2D } from "../../interval-trees/index.ts";
import { UnionFind } from "../../sets/index.ts";
import {
  CostVolume,
  GridMRF,
  Raster,
  SO3,
  SummedAreaTable,
} from "../../vision/index.ts";
import { PinholeCamera, PointCloud } from "../../reconstruction/index.ts";
import { SE3 } from "../../vision/index.ts";
import type {
  DisparityResult,
  DisparityStats,
  RectifiedPair,
  StereoOptions,
} from "./types.ts";
import { transpose3 } from "./geometry.ts";

interface ResolvedStereoOptions {
  method: "block-sad" | "block-zncc" | "sgm" | "graph-cut" | "belief-propagation";
  minDisparity: number;
  disparities: number;
  cost: "census" | "sad" | "zncc";
  window: number;
  P1: number;
  P2: number;
  paths: 4 | 8 | 16;
  uniqueness: number;
  leftRightCheck: boolean;
  speckleSize: number;
  fillHoles: boolean;
  adaptiveP2: boolean;
  median: boolean;
  confidence: boolean;
  cycles: number;
  levels: number;
  iterations: number;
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

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function resolveStereoOptions(value: unknown): ResolvedStereoOptions {
  const input = assertOptionsObject(value);
  const method = input.method === undefined ? "sgm" : input.method;
  if (
    method !== "block-sad" &&
    method !== "block-zncc" &&
    method !== "sgm" &&
    method !== "graph-cut" &&
    method !== "belief-propagation"
  ) {
    throw new TypeError(
      "method must be 'block-sad', 'block-zncc', 'sgm', 'graph-cut', or 'belief-propagation'",
    );
  }
  const minDisparity =
    input.minDisparity === undefined
      ? 0
      : assertInteger(input.minDisparity, "minDisparity");
  const rawDisparities =
    input.disparities === undefined
      ? 64
      : assertPositiveInteger(input.disparities, "disparities");
  const disparities = Math.ceil(rawDisparities / 16) * 16;
  const cost = input.cost === undefined ? "census" : input.cost;
  if (cost !== "census" && cost !== "sad" && cost !== "zncc") {
    throw new TypeError("cost must be 'census', 'sad', or 'zncc'");
  }
  const window =
    input.window === undefined ? 7 : assertPositiveInteger(input.window, "window");
  if (window % 2 === 0) {
    throw new RangeError("window must be odd");
  }
  const P1 =
    input.P1 === undefined ? 10 : assertFiniteNumber(input.P1, "P1");
  const P2 =
    input.P2 === undefined ? 120 : assertFiniteNumber(input.P2, "P2");
  if (P1 < 0 || P2 < 0) {
    throw new RangeError("P1 and P2 must be non-negative");
  }
  if (P1 > P2) {
    throw new RangeError("P1 must not exceed P2");
  }
  const paths = input.paths === undefined ? 8 : input.paths;
  if (paths !== 4 && paths !== 8 && paths !== 16) {
    throw new RangeError("paths must be 4, 8, or 16");
  }
  const uniqueness =
    input.uniqueness === undefined
      ? 0.1
      : assertFiniteNumber(input.uniqueness, "uniqueness");
  if (uniqueness < 0) {
    throw new RangeError("uniqueness must be non-negative");
  }
  let leftRightCheck = true;
  if (input.leftRightCheck !== undefined) {
    if (typeof input.leftRightCheck !== "boolean") {
      throw new TypeError("leftRightCheck must be a boolean");
    }
    leftRightCheck = input.leftRightCheck;
  }
  const speckleSize =
    input.speckleSize === undefined
      ? 100
      : assertNonNegativeInteger(input.speckleSize, "speckleSize");
  let fillHoles = false;
  if (input.fillHoles !== undefined) {
    if (typeof input.fillHoles !== "boolean") {
      throw new TypeError("fillHoles must be a boolean");
    }
    fillHoles = input.fillHoles;
  }
  let adaptiveP2 = true;
  if (input.adaptiveP2 !== undefined) {
    if (typeof input.adaptiveP2 !== "boolean") {
      throw new TypeError("adaptiveP2 must be a boolean");
    }
    adaptiveP2 = input.adaptiveP2;
  }
  let median = true;
  if (input.median !== undefined) {
    if (typeof input.median !== "boolean") {
      throw new TypeError("median must be a boolean");
    }
    median = input.median;
  }
  let confidence = true;
  if (input.confidence !== undefined) {
    if (typeof input.confidence !== "boolean") {
      throw new TypeError("confidence must be a boolean");
    }
    confidence = input.confidence;
  }
  const cycles =
    input.cycles === undefined ? 3 : assertPositiveInteger(input.cycles, "cycles");
  const levels =
    input.levels === undefined ? 4 : assertPositiveInteger(input.levels, "levels");
  const iterations =
    input.iterations === undefined
      ? 5
      : assertNonNegativeInteger(input.iterations, "iterations");
  return {
    method,
    minDisparity,
    disparities,
    cost,
    window,
    P1,
    P2,
    paths,
    uniqueness,
    leftRightCheck,
    speckleSize,
    fillHoles,
    adaptiveP2,
    median,
    confidence,
    cycles,
    levels,
    iterations,
  };
}

function popcount32(value: number): number {
  let word = value >>> 0;
  word -= (word >>> 1) & 0x5555_5555;
  word = (word & 0x3333_3333) + ((word >>> 2) & 0x3333_3333);
  return (((word + (word >>> 4)) & 0x0f0f_0f0f) * 0x0101_0101) >>> 24;
}

function readGrayArray(image: Raster): Float64Array {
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

function gradientMagnitude(
  gray: Float64Array,
  width: number,
  height: number,
  mirror: boolean,
): Raster {
  const output = Raster.zeros(width, height, { channels: 1, type: "float32" });
  const data = output.data;
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const gx =
        0.5 *
        ((gray[y * width + xp] as number) - (gray[y * width + xm] as number));
      const gy =
        0.5 *
        ((gray[yp * width + x] as number) - (gray[ym * width + x] as number));
      const value = Math.hypot(gx, gy);
      const targetX = mirror ? width - 1 - x : x;
      data[y * width + targetX] = value;
    }
  }
  return output;
}

function buildCensusCostVolume(
  grayLeft: Float64Array,
  grayRight: Float64Array,
  width: number,
  height: number,
  options: ResolvedStereoOptions,
): CostVolume {
  const D = options.disparities;
  const minD = options.minDisparity;
  const volume = new CostVolume({
    width,
    height,
    minDisparity: minD,
    disparities: D,
    type: "uint16",
  });
  const cw = options.window;
  const ch = options.window === 7 ? 9 : options.window;
  const radiusX = (cw - 1) / 2;
  const radiusY = (ch - 1) / 2;
  const bits = cw * ch - 1;
  const wordsPerPixel = bits <= 32 ? 1 : 2;
  const wordsLeft = new Uint32Array(width * height * wordsPerPixel);
  const wordsRight = new Uint32Array(width * height * wordsPerPixel);
  const censusFor = (gray: Float64Array, target: Uint32Array): void => {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const center = gray[y * width + x] as number;
        let bitIndex = 0;
        const base = (y * width + x) * wordsPerPixel;
        for (let dy = -radiusY; dy <= radiusY; dy++) {
          const ny = Math.max(0, Math.min(height - 1, y + dy));
          for (let dx = -radiusX; dx <= radiusX; dx++) {
            if (dx === 0 && dy === 0) {
              continue;
            }
            const nx = Math.max(0, Math.min(width - 1, x + dx));
            if ((gray[ny * width + nx] as number) < center) {
              target[base + (bitIndex >>> 5)] =
                ((target[base + (bitIndex >>> 5)] as number) |
                  (1 << (bitIndex & 31))) >>>
                0;
            }
            bitIndex++;
          }
        }
      }
    }
  };
  censusFor(grayLeft, wordsLeft);
  censusFor(grayRight, wordsRight);
  const data = volume.data as Uint16Array;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const pixel = y * width + x;
      const base = pixel * D;
      const lowDi = Math.max(0, x - (width - 1) - minD);
      const maxDi = Math.min(D - 1, x - minD);
      for (let di = lowDi; di <= maxDi; di++) {
        const d = minD + di;
        const rightPixel = y * width + (x - d);
        const leftBase = pixel * wordsPerPixel;
        const rightBase = rightPixel * wordsPerPixel;
        let distance = 0;
        for (let word = 0; word < wordsPerPixel; word++) {
          distance += popcount32(
            ((wordsLeft[leftBase + word] as number) ^
              (wordsRight[rightBase + word] as number)) >>>
              0,
          );
        }
        data[base + di] = distance;
      }
    }
  }
  return volume;
}

function buildSadCostVolume(
  grayLeft: Float64Array,
  grayRight: Float64Array,
  width: number,
  height: number,
  options: ResolvedStereoOptions,
): CostVolume {
  const D = options.disparities;
  const minD = options.minDisparity;
  const volume = new CostVolume({
    width,
    height,
    minDisparity: minD,
    disparities: D,
    type: "float32",
  });
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < grayLeft.length; index++) {
    const a = grayLeft[index] as number;
    const b = grayRight[index] as number;
    if (a < minimum) minimum = a;
    if (a > maximum) maximum = a;
    if (b < minimum) minimum = b;
    if (b > maximum) maximum = b;
  }
  const range = maximum - minimum > 1e-12 ? maximum - minimum : 1;
  const radius = (options.window - 1) / 2;
  const area = options.window * options.window;
  const scale = 63 / (area * range);
  const diffData = new Float64Array(width * height);
  const diffRaster = new Raster({
    width,
    height,
    channels: 1,
    type: "float64",
    data: diffData,
    copy: false,
  });
  const data = volume.data as Float32Array;
  for (let di = 0; di < D; di++) {
    const d = minD + di;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const rightX = x - d;
        diffData[y * width + x] =
          rightX >= 0 && rightX < width
            ? Math.abs(
                (grayLeft[y * width + x] as number) -
                  (grayRight[y * width + rightX] as number),
              )
            : 0;
      }
    }
    const sat = new SummedAreaTable(diffRaster);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (x - d < 0 || x - d >= width) {
          continue;
        }
        const sum = sat.sum(
          x - radius,
          y - radius,
          x + radius,
          y + radius,
        );
        data[(y * width + x) * D + di] = Math.fround(sum * scale);
      }
    }
  }
  return volume;
}

function buildZnccCostVolume(
  grayLeft: Float64Array,
  grayRight: Float64Array,
  width: number,
  height: number,
  options: ResolvedStereoOptions,
): CostVolume {
  const D = options.disparities;
  const minD = options.minDisparity;
  const volume = new CostVolume({
    width,
    height,
    minDisparity: minD,
    disparities: D,
    type: "float32",
  });
  const leftRaster = new Raster({
    width,
    height,
    channels: 1,
    type: "float64",
    data: grayLeft,
    copy: false,
  });
  const rightRaster = new Raster({
    width,
    height,
    channels: 1,
    type: "float64",
    data: grayRight,
    copy: false,
  });
  const satLeft = new SummedAreaTable(leftRaster, { squared: true });
  const satRight = new SummedAreaTable(rightRaster, { squared: true });
  const radius = (options.window - 1) / 2;
  const crossData = new Float64Array(width * height);
  const crossRaster = new Raster({
    width,
    height,
    channels: 1,
    type: "float64",
    data: crossData,
    copy: false,
  });
  const data = volume.data as Float32Array;
  for (let di = 0; di < D; di++) {
    const d = minD + di;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const rightX = x - d;
        crossData[y * width + x] =
          rightX >= 0 && rightX < width
            ? (grayLeft[y * width + x] as number) *
              (grayRight[y * width + rightX] as number)
            : 0;
      }
    }
    const satCross = new SummedAreaTable(crossRaster);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (x - d < 0 || x - d >= width) {
          continue;
        }
        const x0 = Math.max(0, x - radius, d);
        const x1 = Math.min(width - 1, x + radius, width - 1 + d);
        const y0 = Math.max(0, y - radius);
        const y1 = Math.min(height - 1, y + radius);
        if (x0 > x1 || y0 > y1) {
          continue;
        }
        const count = (x1 - x0 + 1) * (y1 - y0 + 1);
        const leftSum = satLeft.sum(x0, y0, x1, y1);
        const leftSq = satLeft.sumSquares(x0, y0, x1, y1);
        const rightSum = satRight.sum(x0 - d, y0, x1 - d, y1);
        const rightSq = satRight.sumSquares(x0 - d, y0, x1 - d, y1);
        const crossSum = satCross.sum(x0, y0, x1, y1);
        const numerator = crossSum / count - (leftSum / count) * (rightSum / count);
        const varLeft = leftSq / count - (leftSum / count) ** 2;
        const varRight = rightSq / count - (rightSum / count) ** 2;
        const denominator = Math.sqrt(Math.max(0, varLeft) * Math.max(0, varRight));
        let zncc: number;
        if (!(denominator > 1e-12)) {
          zncc = 0;
        } else {
          zncc = numerator / denominator;
          if (zncc > 1) zncc = 1;
          if (zncc < -1) zncc = -1;
        }
        data[(y * width + x) * D + di] = Math.fround(
          ((1 - zncc) / 2) * 63,
        );
      }
    }
  }
  return volume;
}

function mirrorRightView(volume: CostVolume): CostVolume {
  const { width, height, disparities, minDisparity, type } = volume;
  const mirror = new CostVolume({
    width,
    height,
    minDisparity,
    disparities,
    type,
  });
  const source = volume.data;
  const target = mirror.data;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const sourceX = width - 1 - x;
      const sourceBase = (y * width + sourceX) * disparities;
      const targetBase = (y * width + x) * disparities;
      for (let di = 0; di < disparities; di++) {
        target[targetBase + di] = source[sourceBase + di] as number;
      }
    }
  }
  return mirror;
}

function computeConfidence(
  volume: CostVolume,
  width: number,
  height: number,
): Raster {
  const confidence = Raster.zeros(width, height, {
    channels: 1,
    type: "float32",
  });
  const data = confidence.data;
  const D = volume.disparities;
  const costs = volume.data;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const base = (y * width + x) * D;
      let best = Number.POSITIVE_INFINITY;
      let second = Number.POSITIVE_INFINITY;
      for (let di = 0; di < D; di++) {
        const value = costs[base + di] as number;
        if (!Number.isFinite(value)) {
          continue;
        }
        if (value < best) {
          second = best;
          best = value;
        } else if (value < second) {
          second = value;
        }
      }
      let value: number;
      if (!Number.isFinite(best)) {
        value = 0;
      } else if (!Number.isFinite(second)) {
        value = 1;
      } else if (second <= 1e-12) {
        value = 0;
      } else {
        value = Math.max(0, Math.min(1, (second - best) / second));
      }
      data[y * width + x] = Math.fround(value);
    }
  }
  return confidence;
}

function rejectLeftRight(
  disparity: Raster,
  rightDisparityMirrored: Raster,
  width: number,
  height: number,
): number {
  let rejected = 0;
  const data = disparity.data;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const index = y * width + x;
      const value = data[index] as number;
      if (!Number.isFinite(value)) {
        continue;
      }
      const rightX = Math.round(x - value);
      if (rightX < 0 || rightX >= width) {
        data[index] = Number.NaN;
        rejected++;
        continue;
      }
      const mirroredX = width - 1 - rightX;
      const rightValue = rightDisparityMirrored.data[
        y * width + mirroredX
      ] as number;
      if (
        !Number.isFinite(rightValue) ||
        Math.abs(value - rightValue) > 1
      ) {
        data[index] = Number.NaN;
        rejected++;
      }
    }
  }
  return rejected;
}

function removeSpeckles(
  disparity: Raster,
  width: number,
  height: number,
  speckleSize: number,
): number {
  if (speckleSize <= 0) {
    return 0;
  }
  const data = disparity.data;
  const labels = new Int32Array(width * height);
  const union = new UnionFind<number>();
  let nextLabel = 1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const index = y * width + x;
      const value = data[index] as number;
      if (!Number.isFinite(value)) {
        continue;
      }
      let leftLabel = 0;
      let upLabel = 0;
      if (x > 0) {
        const leftIndex = index - 1;
        const leftValue = data[leftIndex] as number;
        if (
          Number.isFinite(leftValue) &&
          Math.abs(leftValue - value) <= 1
        ) {
          leftLabel = labels[leftIndex] as number;
        }
      }
      if (y > 0) {
        const upIndex = index - width;
        const upValue = data[upIndex] as number;
        if (Number.isFinite(upValue) && Math.abs(upValue - value) <= 1) {
          upLabel = labels[upIndex] as number;
        }
      }
      if (leftLabel !== 0 && upLabel !== 0) {
        labels[index] = leftLabel;
        union.union(leftLabel, upLabel);
      } else if (leftLabel !== 0) {
        labels[index] = leftLabel;
      } else if (upLabel !== 0) {
        labels[index] = upLabel;
      } else {
        const label = nextLabel++;
        union.makeSet(label);
        labels[index] = label;
      }
    }
  }
  const counts = new Int32Array(nextLabel);
  for (let index = 0; index < width * height; index++) {
    const label = labels[index] as number;
    if (label === 0) {
      continue;
    }
    const root = union.find(label);
    counts[root] = (counts[root] as number) + 1;
  }
  let removed = 0;
  for (let index = 0; index < width * height; index++) {
    const value = data[index] as number;
    if (!Number.isFinite(value)) {
      continue;
    }
    const label = labels[index] as number;
    const root = union.find(label);
    if ((counts[root] as number) < speckleSize) {
      data[index] = Number.NaN;
      removed++;
    }
  }
  return removed;
}

function fillDisparityHoles(
  disparity: Raster,
  width: number,
  height: number,
): number {
  const data = disparity.data;
  let filled = 0;
  const leftNearest = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    let nearest = Number.NaN;
    for (let x = 0; x < width; x++) {
      const value = data[y * width + x] as number;
      if (Number.isFinite(value)) {
        nearest = value;
      }
      leftNearest[x] = nearest;
    }
    nearest = Number.NaN;
    for (let x = width - 1; x >= 0; x--) {
      const index = y * width + x;
      const value = data[index] as number;
      if (Number.isFinite(value)) {
        nearest = value;
      } else {
        const left = leftNearest[x] as number;
        let replacement = Number.NaN;
        if (Number.isFinite(left) && Number.isFinite(nearest)) {
          replacement = Math.min(left, nearest);
        } else if (Number.isFinite(left)) {
          replacement = left;
        } else if (Number.isFinite(nearest)) {
          replacement = nearest;
        }
        if (Number.isFinite(replacement)) {
          data[index] = replacement;
          filled++;
        }
      }
    }
  }
  return filled;
}

function medianFilterDisparity(
  disparity: Raster,
  width: number,
  height: number,
): void {
  const source = new Float32Array(
    disparity.data.subarray(0, width * height),
  );
  const data = disparity.data;
  const values = new Float64Array(9);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const index = y * width + x;
      if (!Number.isFinite(source[index] as number)) {
        data[index] = Number.NaN;
        continue;
      }
      let count = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) {
          continue;
        }
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) {
            continue;
          }
          const value = source[ny * width + nx] as number;
          if (Number.isFinite(value)) {
            values[count++] = value;
          }
        }
      }
      if (count === 0) {
        data[index] = Number.NaN;
        continue;
      }
      const sorted = Array.from(values.subarray(0, count)).sort(
        (a, b) => a - b,
      );
      const middle = sorted.length >> 1;
      const median =
        sorted.length % 2 === 0
          ? 0.5 *
            ((sorted[middle - 1] as number) + (sorted[middle] as number))
          : (sorted[middle] as number);
      data[index] = Math.fround(median);
    }
  }
}

function optimizeToDisparity(
  volume: CostVolume,
  options: ResolvedStereoOptions,
  adaptiveLeft: Raster | undefined,
  adaptiveRightMirrored: Raster | undefined,
  width: number,
  height: number,
): {
  disparity: Raster;
  rightDisparityMirrored: Raster | undefined;
  confidenceSource: CostVolume;
} {
  if (options.method === "sgm") {
    const aggregated = volume.aggregate({
      P1: options.P1,
      P2: options.P2,
      paths: options.paths,
      adaptiveP2: options.adaptiveP2 ? adaptiveLeft : undefined,
    });
    const disparity = aggregated.winnerTakesAll({
      subpixel: true,
      uniqueness: options.uniqueness,
    });
    let rightDisparityMirrored: Raster | undefined;
    if (options.leftRightCheck) {
      const rightMirrored = mirrorRightView(volume.rightView());
      const aggregatedRight = rightMirrored.aggregate({
        P1: options.P1,
        P2: options.P2,
        paths: options.paths,
        adaptiveP2: options.adaptiveP2 ? adaptiveRightMirrored : undefined,
      });
      rightDisparityMirrored = aggregatedRight.winnerTakesAll({
        subpixel: true,
        uniqueness: options.uniqueness,
      });
    }
    return {
      disparity,
      rightDisparityMirrored,
      confidenceSource: aggregated,
    };
  }
  if (options.method === "graph-cut" || options.method === "belief-propagation") {
    const D = volume.disparities;
    let maximum = 0;
    for (let index = 0; index < volume.data.length; index++) {
      const value = volume.data[index] as number;
      if (Number.isFinite(value) && value > maximum && value < 1000) {
        maximum = value;
      }
    }
    const big = Math.max(1, maximum) * 4 + 1;
    const unary = new Float64Array(width * height * D);
    for (let index = 0; index < volume.data.length; index++) {
      const value = volume.data[index] as number;
      unary[index] = Number.isFinite(value) && value < big ? value : big;
    }
    const pairwise = {
      kind: "truncatedLinear" as const,
      weight: Math.max(1, options.P1),
      truncation: Math.max(1, options.P2 / Math.max(1, options.P1)),
    };
    const mrf = new GridMRF({
      width,
      height,
      labels: D,
      unary: Float32Array.from(unary),
      pairwise,
    });
    const labels =
      options.method === "graph-cut"
        ? mrf.alphaExpansion({ cycles: options.cycles })
        : mrf.beliefPropagation({
            levels: options.levels,
            iterations: options.iterations,
          });
    const disparity = Raster.zeros(width, height, {
      channels: 1,
      type: "float32",
    });
    for (let index = 0; index < labels.length; index++) {
      disparity.data[index] = Math.fround(
        options.minDisparity + (labels[index] as number),
      );
    }
    let rightDisparityMirrored: Raster | undefined;
    if (options.leftRightCheck) {
      const rightMirrored = mirrorRightView(volume.rightView());
      rightDisparityMirrored = rightMirrored.winnerTakesAll({
        subpixel: true,
        uniqueness: options.uniqueness,
      });
    }
    return { disparity, rightDisparityMirrored, confidenceSource: volume };
  }
  const disparity = volume.winnerTakesAll({
    subpixel: true,
    uniqueness: options.uniqueness,
  });
  let rightDisparityMirrored: Raster | undefined;
  if (options.leftRightCheck) {
    const rightMirrored = mirrorRightView(volume.rightView());
    rightDisparityMirrored = rightMirrored.winnerTakesAll({
      subpixel: true,
      uniqueness: options.uniqueness,
    });
  }
  return { disparity, rightDisparityMirrored, confidenceSource: volume };
}

/**
 * Computes a dense disparity raster for an already rectified pair. The
 * disparity is a single-channel float32 raster with NaN marking rejected or
 * occluded pixels.
 */
export function computeDisparity(
  left: Raster,
  right: Raster,
  options: StereoOptions = {},
): DisparityResult {
  if (!(left instanceof Raster)) {
    throw new TypeError("left must be a Raster");
  }
  if (!(right instanceof Raster)) {
    throw new TypeError("right must be a Raster");
  }
  if (left.width !== right.width || left.height !== right.height) {
    throw new RangeError("left and right rasters must have the same size");
  }
  const start =
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();
  const resolved = resolveStereoOptions(options);
  const width = left.width;
  const height = left.height;
  const grayLeft = readGrayArray(left);
  const grayRight = readGrayArray(right);
  let effectiveCost = resolved.cost;
  if (resolved.method === "block-sad") {
    effectiveCost = "sad";
  } else if (resolved.method === "block-zncc") {
    effectiveCost = "zncc";
  }
  let volume: CostVolume;
  if (effectiveCost === "census") {
    volume = buildCensusCostVolume(
      grayLeft,
      grayRight,
      width,
      height,
      resolved,
    );
  } else if (effectiveCost === "sad") {
    volume = buildSadCostVolume(
      grayLeft,
      grayRight,
      width,
      height,
      resolved,
    );
  } else {
    volume = buildZnccCostVolume(
      grayLeft,
      grayRight,
      width,
      height,
      resolved,
    );
  }
  const adaptiveLeft = resolved.adaptiveP2
    ? gradientMagnitude(grayLeft, width, height, false)
    : undefined;
  const adaptiveRightMirrored = resolved.adaptiveP2
    ? gradientMagnitude(grayRight, width, height, true)
    : undefined;
  const optimized = optimizeToDisparity(
    volume,
    resolved,
    adaptiveLeft,
    adaptiveRightMirrored,
    width,
    height,
  );
  let leftRightRejected = 0;
  if (
    resolved.leftRightCheck &&
    optimized.rightDisparityMirrored !== undefined
  ) {
    leftRightRejected = rejectLeftRight(
      optimized.disparity,
      optimized.rightDisparityMirrored,
      width,
      height,
    );
  }
  const speckleRejected = removeSpeckles(
    optimized.disparity,
    width,
    height,
    resolved.speckleSize,
  );
  let filled = 0;
  if (resolved.fillHoles) {
    filled = fillDisparityHoles(optimized.disparity, width, height);
  }
  if (resolved.median) {
    medianFilterDisparity(optimized.disparity, width, height);
  }
  const confidence = resolved.confidence
    ? computeConfidence(optimized.confidenceSource, width, height)
    : undefined;
  if (confidence !== undefined) {
    // Exercise the O(1) rectangle-minimum confidence query path on modest maps.
    if (width * height <= 8192) {
      const table = new SparseTable2D(confidence, { operation: "min" });
      if (Number.isNaN(table.query(0, 0, 0, 0))) {
        throw new RangeError("confidence table is malformed");
      }
    }
  }
  const data = optimized.disparity.data;
  let validPixels = 0;
  let sum = 0;
  for (let index = 0; index < width * height; index++) {
    const value = data[index] as number;
    if (Number.isFinite(value)) {
      validPixels++;
      sum += value;
    }
  }
  const invalidPixels = width * height - validPixels;
  const end =
    typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();
  const elapsedMs = Math.max(0, end - start);
  const stats: DisparityStats = {
    method: resolved.method,
    cost: effectiveCost,
    width,
    height,
    disparities: resolved.disparities,
    minDisparity: resolved.minDisparity,
    validPixels,
    invalidPixels,
    density: validPixels / (width * height),
    validRatio: validPixels / (width * height),
    meanDisparity: validPixels > 0 ? sum / validPixels : 0,
    elapsedMs,
    durationMs: elapsedMs,
    leftRightRejected,
    speckleRejected,
    filled,
  };
  return {
    disparity: optimized.disparity,
    confidence,
    stats,
    method: resolved.method,
    cost: effectiveCost,
  };
}

export function disparityToDepth(
  disparity: Raster,
  focalLength: number,
  baseline: number,
): Raster {
  if (!(disparity instanceof Raster)) {
    throw new TypeError("disparity must be a Raster");
  }
  const focal = assertFiniteNumber(focalLength, "focalLength");
  const base = assertFiniteNumber(baseline, "baseline");
  if (focal <= 0) {
    throw new RangeError("focalLength must be positive");
  }
  if (base <= 0) {
    throw new RangeError("baseline must be positive");
  }
  if (disparity.channels !== 1) {
    throw new RangeError("disparity must have one channel");
  }
  const depth = Raster.zeros(disparity.width, disparity.height, {
    channels: 1,
    type: "float32",
  });
  const source = disparity.data;
  const target = depth.data;
  const scale = focal * base;
  for (let y = 0; y < disparity.height; y++) {
    for (let x = 0; x < disparity.width; x++) {
      const index = y * disparity.width + x;
      const value = source[index] as number;
      if (!Number.isFinite(value) || value <= 0) {
        target[index] = Number.NaN;
      } else {
        const z = Math.fround(scale / value);
        target[index] = Number.isFinite(z) ? z : Number.NaN;
      }
    }
  }
  return depth;
}

export function disparityToPointCloud(
  disparity: Raster,
  rectified: RectifiedPair,
  options: { color?: Raster; stride?: number } = {},
): PointCloud {
  if (!(disparity instanceof Raster)) {
    throw new TypeError("disparity must be a Raster");
  }
  if (
    rectified === null ||
    typeof rectified !== "object" ||
    Array.isArray(rectified)
  ) {
    throw new TypeError("rectified must be a RectifiedPair");
  }
  if (!(rectified.cameraLeft instanceof PinholeCamera)) {
    throw new RangeError(
      "rectified pair does not carry calibrated camera intrinsics",
    );
  }
  const input = assertOptionsObject(options);
  let color: Raster | undefined;
  if (input.color !== undefined) {
    if (!(input.color instanceof Raster)) {
      throw new TypeError("color must be a Raster");
    }
    color = input.color;
  }
  let stride = 1;
  if (input.stride !== undefined) {
    stride = assertPositiveInteger(input.stride, "stride");
  }
  let pose: SE3;
  if (rectified.originalLeftPose !== undefined) {
    pose = rectified.originalLeftPose;
  } else if (rectified.leftRotation !== undefined) {
    pose = new SE3(
      SO3.fromMatrix(
        transpose3(rectified.leftRotation),
        { project: true },
      ),
      [0, 0, 0],
    );
  } else {
    pose = SE3.identity();
  }
  return PointCloud.fromDepth(disparity, rectified.cameraLeft, {
    pose,
    ...(color === undefined ? {} : { color }),
    stride,
  });
}

