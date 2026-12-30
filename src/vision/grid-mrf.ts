import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  readString,
  serializeRecord,
  type Serializable,
  type SerializedRecord,
} from "../core/index.ts";
import {
  assertPositiveInteger,
  readRasterValue,
  type RasterLike,
} from "../core/raster.ts";
import { CostVolume } from "./cost-volume.ts";
import { GridMaxFlow } from "./grid-max-flow.ts";
import { Raster } from "./raster.ts";

export type PairwiseModel =
  | { kind: "potts"; weight: number }
  | { kind: "truncatedLinear"; weight: number; truncation: number }
  | { kind: "truncatedQuadratic"; weight: number; truncation: number };

export interface GridMRFOptions {
  width: number;
  height: number;
  labels: number;
  unary: CostVolume | Float32Array;
  pairwise: PairwiseModel;
  edgeWeights?: Raster;
}

interface Level {
  width: number;
  height: number;
  unary: Float64Array;
  multipliers: Float64Array;
  messages: Float64Array;
}

function assertInteger(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  return value;
}

function assertFinite(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function normalizeModel(model: PairwiseModel): PairwiseModel {
  if (model === null || typeof model !== "object") {
    throw new TypeError("pairwise model must be an object");
  }
  const kind = model.kind;
  if (
    kind !== "potts" &&
    kind !== "truncatedLinear" &&
    kind !== "truncatedQuadratic"
  ) {
    throw new TypeError("pairwise model kind is invalid");
  }
  const weight = assertFinite(model.weight, "pairwise.weight");
  if (weight < 0) {
    throw new RangeError("pairwise.weight must be non-negative");
  }
  if (kind === "potts") {
    return { kind, weight };
  }
  const truncation = assertFinite(
    (model as { truncation?: unknown }).truncation,
    "pairwise.truncation",
  );
  if (truncation <= 0) {
    throw new RangeError("pairwise.truncation must be positive");
  }
  return { kind, weight, truncation };
}

function pairValue(model: PairwiseModel, a: number, b: number): number {
  switch (model.kind) {
    case "potts":
      return a === b ? 0 : 1;
    case "truncatedLinear": {
      const difference = Math.abs(a - b);
      return Math.min(difference, model.truncation);
    }
    case "truncatedQuadratic": {
      const difference = a - b;
      const squared = difference * difference;
      return Math.min(squared, model.truncation);
    }
  }
}

function computeMessage(
  model: PairwiseModel,
  f: Float64Array,
  weight: number,
  out: Float64Array,
  scratchV: Int32Array,
  scratchZ: Float64Array,
): void {
  const L = f.length;
  let min1 = Number.POSITIVE_INFINITY;
  for (let i = 0; i < L; i++) {
    const value = f[i] as number;
    if (value < min1) {
      min1 = value;
    }
  }
  if (weight === 0) {
    out.fill(min1);
    return;
  }
  if (model.kind === "potts") {
    let smallest = Number.POSITIVE_INFINITY;
    let second = Number.POSITIVE_INFINITY;
    let argmin = -1;
    for (let i = 0; i < L; i++) {
      const value = f[i] as number;
      if (value < smallest) {
        second = smallest;
        smallest = value;
        argmin = i;
      } else if (value < second) {
        second = value;
      }
    }
    for (let b = 0; b < L; b++) {
      const other = b === argmin ? second : smallest;
      const candidate = other + weight;
      const same = f[b] as number;
      out[b] = same < candidate ? same : candidate;
    }
    return;
  }
  if (model.kind === "truncatedLinear") {
    const cap = min1 + weight * model.truncation;
    let running = f[0] as number;
    out[0] = running;
    for (let i = 1; i < L; i++) {
      const value = f[i] as number;
      running = value < running + weight ? value : running + weight;
      out[i] = running;
    }
    running = out[L - 1] as number;
    if (running > cap) {
      out[L - 1] = cap;
      running = cap;
    }
    for (let i = L - 2; i >= 0; i--) {
      const value = out[i] as number;
      running = value < running + weight ? value : running + weight;
      out[i] = running < cap ? running : cap;
      running = out[i] as number;
    }
    return;
  }
  const cap = min1 + weight * model.truncation;
  let k = 0;
  scratchV[0] = 0;
  scratchZ[0] = Number.NEGATIVE_INFINITY;
  scratchZ[1] = Number.POSITIVE_INFINITY;
  for (let q = 1; q < L; q++) {
    let intersection: number;
    while (true) {
      const p = scratchV[k] as number;
      const fp = f[p] as number;
      const fq = f[q] as number;
      intersection =
        (fq + weight * q * q - (fp + weight * p * p)) /
        (2 * weight * (q - p));
      if (intersection <= (scratchZ[k] as number)) {
        k--;
        if (k < 0) {
          k = 0;
          break;
        }
      } else {
        break;
      }
    }
    k++;
    scratchV[k] = q;
    scratchZ[k] = intersection as number;
    scratchZ[k + 1] = Number.POSITIVE_INFINITY;
  }
  k = 0;
  for (let q = 0; q < L; q++) {
    while ((scratchZ[k + 1] as number) < q) {
      k++;
    }
    const p = scratchV[k] as number;
    const value = (f[p] as number) + weight * (q - p) * (q - p);
    out[q] = value < cap ? value : cap;
  }
}

export class GridMRF implements Serializable {
  readonly width: number;
  readonly height: number;
  readonly labels: number;
  readonly pairwise: PairwiseModel;
  private readonly _unary: Float64Array;
  private readonly _edgeWeights: Raster | undefined;
  private readonly _multipliers: Float64Array;

  constructor(options: GridMRFOptions) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.width = assertPositiveInteger(options.width, "width");
    this.height = assertPositiveInteger(options.height, "height");
    this.labels = assertPositiveInteger(options.labels, "labels");
    this.pairwise = normalizeModel(options.pairwise);
    const N = this.width * this.height;
    const L = this.labels;
    const unary = options.unary;
    let values: Float64Array;
    if (unary instanceof CostVolume) {
      if (
        unary.width !== this.width ||
        unary.height !== this.height ||
        unary.disparities !== L
      ) {
        throw new RangeError("unary cost volume shape must match width, height, and labels");
      }
      values = new Float64Array(N * L);
      for (let i = 0; i < N * L; i++) {
        const value = unary.data[i] as number;
        if (!Number.isFinite(value)) {
          throw new TypeError("unary costs must be finite");
        }
        values[i] = value;
      }
    } else {
      if (
        unary === null ||
        (typeof unary !== "object" && typeof unary !== "function") ||
        typeof (unary as { length?: unknown }).length !== "number"
      ) {
        throw new TypeError("unary must be a CostVolume or Float32Array");
      }
      const length = (unary as { length: number }).length;
      if (length !== N * L) {
        throw new RangeError(`unary must have length ${N * L}`);
      }
      values = new Float64Array(N * L);
      for (let i = 0; i < N * L; i++) {
        const value = (unary as ArrayLike<number>)[i] as number;
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError("unary costs must be finite");
        }
        values[i] = value;
      }
    }
    this._unary = values;

    let edgeWeights: Raster | undefined;
    const multipliers = new Float64Array(N * 2);
    multipliers.fill(1);
    if (options.edgeWeights !== undefined) {
      const source = options.edgeWeights;
      if (source === null || typeof source !== "object") {
        throw new TypeError("edgeWeights must be a Raster");
      }
      if (source.width !== this.width || source.height !== this.height) {
        throw new RangeError("edgeWeights shape must match the MRF");
      }
      const channels = (source as { channels?: unknown }).channels ?? 1;
      if (channels !== 2) {
        throw new RangeError("edgeWeights must have 2 channels (E, S)");
      }
      const copied = new Float64Array(N * 2);
      for (let y = 0; y < this.height; y++) {
        for (let x = 0; x < this.width; x++) {
          const p = y * this.width + x;
          for (let c = 0; c < 2; c++) {
            const value = readRasterValue(source, x, y, c);
            if (value < 0) {
              throw new RangeError("edgeWeights must be non-negative");
            }
            copied[p * 2 + c] = value;
            multipliers[p * 2 + c] = value;
          }
        }
      }
      edgeWeights = new Raster({
        width: this.width,
        height: this.height,
        channels: 2,
        type: "float64",
        data: copied,
      });
    }
    this._edgeWeights = edgeWeights;
    this._multipliers = multipliers;
  }

  private _validateLabeling(labeling: ArrayLike<number>): Int32Array {
    if (
      labeling === null ||
      (typeof labeling !== "object" && typeof labeling !== "function") ||
      typeof (labeling as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("labeling must be an array-like of labels");
    }
    const N = this.width * this.height;
    if (labeling.length !== N) {
      throw new RangeError(`labeling must have length ${N}`);
    }
    const result = new Int32Array(N);
    for (let p = 0; p < N; p++) {
      const label = assertInteger(labeling[p], `label[${p}]`);
      if (label < 0 || label >= this.labels) {
        throw new RangeError(`label[${p}] is out of range`);
      }
      result[p] = label;
    }
    return result;
  }

  private _horizontalMultiplier(p: number, q: number): number {
    return (this._multipliers[Math.min(p, q) * 2] as number);
  }

  private _verticalMultiplier(p: number, q: number): number {
    return (this._multipliers[Math.min(p, q) * 2 + 1] as number);
  }

  energy(labeling: ArrayLike<number>): number {
    const labels = this._validateLabeling(labeling);
    const { width, height, labels: L, pairwise, _unary: unary } = this;
    const N = width * height;
    let total = 0;
    for (let p = 0; p < N; p++) {
      total += unary[p * L + (labels[p] as number)] as number;
    }
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        const a = labels[p] as number;
        if (x + 1 < width) {
          const q = p + 1;
          const b = labels[q] as number;
          const weight =
            pairwise.weight * (this._multipliers[p * 2] as number);
          if (weight !== 0) {
            total += weight * pairValue(pairwise, a, b);
          }
        }
        if (y + 1 < height) {
          const q = p + width;
          const b = labels[q] as number;
          const weight =
            pairwise.weight * (this._multipliers[p * 2 + 1] as number);
          if (weight !== 0) {
            total += weight * pairValue(pairwise, a, b);
          }
        }
      }
    }
    return total;
  }

  private _buildLevels(count: number): Level[] {
    const L = this.labels;
    const levels: Level[] = [];
    let width = this.width;
    let height = this.height;
    let unary = this._unary;
    let multipliers = this._multipliers;
    levels.push({
      width,
      height,
      unary,
      multipliers,
      messages: new Float64Array(width * height * 4 * L),
    });
    for (let level = 1; level < count; level++) {
      const coarseW = Math.ceil(width / 2);
      const coarseH = Math.ceil(height / 2);
      const coarseUnary = new Float64Array(coarseW * coarseH * L);
      const coarseMultipliers = new Float64Array(coarseW * coarseH * 2);
      for (let cy = 0; cy < coarseH; cy++) {
        for (let cx = 0; cx < coarseW; cx++) {
          const cp = cy * coarseW + cx;
          let countX = 0;
          let countY = 0;
          let sumE = 0;
          let sumS = 0;
          for (let dy = 0; dy < 2; dy++) {
            const fy = cy * 2 + dy;
            if (fy >= height) continue;
            for (let dx = 0; dx < 2; dx++) {
              const fx = cx * 2 + dx;
              if (fx >= width) continue;
              const fp = fy * width + fx;
              const fineBase = fp * L;
              const coarseBase = cp * L;
              for (let l = 0; l < L; l++) {
                coarseUnary[coarseBase + l] =
                  (coarseUnary[coarseBase + l] as number) +
                  (unary[fineBase + l] as number);
              }
              sumE += multipliers[fp * 2] as number;
              sumS += multipliers[fp * 2 + 1] as number;
              countX++;
              countY++;
            }
          }
          coarseMultipliers[cp * 2] = countX > 0 ? sumE / countX : 1;
          coarseMultipliers[cp * 2 + 1] = countY > 0 ? sumS / countY : 1;
        }
      }
      width = coarseW;
      height = coarseH;
      unary = coarseUnary;
      multipliers = coarseMultipliers;
      levels.push({
        width,
        height,
        unary,
        multipliers,
        messages: new Float64Array(width * height * 4 * L),
      });
    }
    return levels;
  }

  private _warmStart(
    fine: Level,
    coarse: Level,
  ): Float64Array {
    const L = this.labels;
    const messages = fine.messages;
    const coarseMessages = coarse.messages;
    const fineW = fine.width;
    const fineH = fine.height;
    const coarseW = coarse.width;
    const coarseH = coarse.height;
    const dirs: ReadonlyArray<readonly [number, number]> = [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ];
    for (let y = 0; y < fineH; y++) {
      for (let x = 0; x < fineW; x++) {
        const cx = Math.min(coarseW - 1, Math.floor(x / 2));
        const cy = Math.min(coarseH - 1, Math.floor(y / 2));
        const p = y * fineW + x;
        const cp = cy * coarseW + cx;
        for (let d = 0; d < 4; d++) {
          const [dx, dy] = dirs[d] as readonly [number, number];
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= fineW || ny >= fineH) {
            continue;
          }
          const target = (p * 4 + d) * L;
          const source = (cp * 4 + d) * L;
          for (let l = 0; l < L; l++) {
            messages[target + l] = coarseMessages[source + l] as number;
          }
        }
      }
    }
    return messages;
  }

  private _runLevel(
    level: Level,
    iterations: number,
    damping: number,
  ): void {
    const { width, height, unary, multipliers, messages } = level;
    const L = this.labels;
    const D = 4;
    const model = this.pairwise;
    const neighbor = new Int32Array(width * height * 4);
    neighbor.fill(-1);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        if (x + 1 < width) neighbor[p * 4] = p + 1;
        if (y + 1 < height) neighbor[p * 4 + 1] = p + width;
        if (x > 0) neighbor[p * 4 + 2] = p - 1;
        if (y > 0) neighbor[p * 4 + 3] = p - width;
      }
    }
    const descriptors: ReadonlyArray<readonly [number, number]> = [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ];
    const base = new Float64Array(L);
    const f = new Float64Array(L);
    const computed = new Float64Array(L);
    const scratchV = new Int32Array(L);
    const scratchZ = new Float64Array(L + 1);
    for (let iteration = 0; iteration < iterations; iteration++) {
      for (let color = 0; color < 2; color++) {
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) {
            if (((x + y) & 1) !== color) {
              continue;
            }
            const p = y * width + x;
            const unaryBase = p * L;
            for (let l = 0; l < L; l++) {
              base[l] = unary[unaryBase + l] as number;
            }
            for (let d = 0; d < D; d++) {
              const q = neighbor[p * 4 + d] as number;
              if (q < 0) continue;
              const opp = (d + 2) % 4;
              const incomingBase = (q * 4 + opp) * L;
              for (let l = 0; l < L; l++) {
                base[l] = (base[l] as number) + (messages[incomingBase + l] as number);
              }
            }
            for (let d = 0; d < D; d++) {
              const q = neighbor[p * 4 + d] as number;
              if (q < 0) continue;
              const opp = (d + 2) % 4;
              const incomingBase = (q * 4 + opp) * L;
              for (let l = 0; l < L; l++) {
                f[l] = (base[l] as number) - (messages[incomingBase + l] as number);
              }
              let multiplier: number;
              if (d === 0) {
                multiplier = multipliers[p * 2] as number;
              } else if (d === 2) {
                multiplier = multipliers[q * 2] as number;
              } else if (d === 1) {
                multiplier = multipliers[p * 2 + 1] as number;
              } else {
                multiplier = multipliers[q * 2 + 1] as number;
              }
              const weight = model.weight * multiplier;
              computeMessage(model, f, weight, computed, scratchV, scratchZ);
              const targetBase = (p * 4 + d) * L;
              let minimum = Number.POSITIVE_INFINITY;
              if (damping === 0) {
                for (let l = 0; l < L; l++) {
                  const value = computed[l] as number;
                  if (value < minimum) minimum = value;
                }
                for (let l = 0; l < L; l++) {
                  messages[targetBase + l] =
                    (computed[l] as number) - minimum;
                }
              } else {
                for (let l = 0; l < L; l++) {
                  const value =
                    damping * (messages[targetBase + l] as number) +
                    (1 - damping) * (computed[l] as number);
                  computed[l] = value;
                  if (value < minimum) minimum = value;
                }
                for (let l = 0; l < L; l++) {
                  messages[targetBase + l] =
                    (computed[l] as number) - minimum;
                }
              }
            }
          }
        }
      }
    }
  }

  private _decode(level: Level): Int32Array {
    const { width, height, unary, messages } = level;
    const L = this.labels;
    const N = width * height;
    const result = new Int32Array(N);
    const neighbor = new Int32Array(N * 4);
    neighbor.fill(-1);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        if (x + 1 < width) neighbor[p * 4] = p + 1;
        if (y + 1 < height) neighbor[p * 4 + 1] = p + width;
        if (x > 0) neighbor[p * 4 + 2] = p - 1;
        if (y > 0) neighbor[p * 4 + 3] = p - width;
      }
    }
    const belief = new Float64Array(L);
    for (let p = 0; p < N; p++) {
      const unaryBase = p * L;
      for (let l = 0; l < L; l++) {
        belief[l] = unary[unaryBase + l] as number;
      }
      for (let d = 0; d < 4; d++) {
        const q = neighbor[p * 4 + d] as number;
        if (q < 0) continue;
        const opp = (d + 2) % 4;
        const incomingBase = (q * 4 + opp) * L;
        for (let l = 0; l < L; l++) {
          belief[l] = (belief[l] as number) + (messages[incomingBase + l] as number);
        }
      }
      let best = 0;
      let bestCost = belief[0] as number;
      for (let l = 1; l < L; l++) {
        const value = belief[l] as number;
        if (value < bestCost) {
          bestCost = value;
          best = l;
        }
      }
      result[p] = best;
    }
    return result;
  }

  private _parseBPOptions(options: {
    iterations?: number;
    levels?: number;
    damping?: number;
  }): { iterations: number; levels: number; damping: number } {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const iterations =
      options.iterations === undefined
        ? 5
        : assertInteger(options.iterations, "iterations");
    if (iterations < 0) {
      throw new RangeError("iterations must be non-negative");
    }
    const levels =
      options.levels === undefined
        ? 1
        : assertInteger(options.levels, "levels");
    if (levels < 1) {
      throw new RangeError("levels must be positive");
    }
    const damping =
      options.damping === undefined
        ? 0
        : assertFinite(options.damping, "damping");
    if (damping < 0 || damping > 1) {
      throw new RangeError("damping must be in [0, 1]");
    }
    return { iterations, levels, damping };
  }

  beliefPropagation(options: {
    iterations?: number;
    levels?: number;
    damping?: number;
  } = {}): Int32Array {
    const { iterations, levels: count, damping } = this._parseBPOptions(options);
    const levels = this._buildLevels(count);
    for (let i = levels.length - 1; i >= 0; i--) {
      const level = levels[i] as Level;
      if (i < levels.length - 1) {
        const coarse = levels[i + 1] as Level;
        this._warmStart(level, coarse);
      }
      this._runLevel(level, iterations, damping);
    }
    return this._decode(levels[0] as Level);
  }

  private _localEnergy(
    p: number,
    label: number,
    labels: Int32Array,
  ): number {
    const { width, height, labels: L, pairwise, _unary: unary } = this;
    const x = p % width;
    const y = (p - x) / width;
    let total = unary[p * L + label] as number;
    if (x + 1 < width) {
      const q = p + 1;
      const weight = pairwise.weight * (this._multipliers[p * 2] as number);
      total += weight * pairValue(pairwise, label, labels[q] as number);
    }
    if (x > 0) {
      const q = p - 1;
      const weight = pairwise.weight * (this._multipliers[q * 2] as number);
      total += weight * pairValue(pairwise, label, labels[q] as number);
    }
    if (y + 1 < height) {
      const q = p + width;
      const weight = pairwise.weight * (this._multipliers[p * 2 + 1] as number);
      total += weight * pairValue(pairwise, label, labels[q] as number);
    }
    if (y > 0) {
      const q = p - width;
      const weight = pairwise.weight * (this._multipliers[q * 2 + 1] as number);
      total += weight * pairValue(pairwise, label, labels[q] as number);
    }
    return total;
  }

  icm(
    initial: ArrayLike<number>,
    options: { iterations?: number } = {},
  ): Int32Array {
    const labels = this._validateLabeling(initial);
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const iterations =
      options.iterations === undefined
        ? 10
        : assertInteger(options.iterations, "iterations");
    if (iterations < 0) {
      throw new RangeError("iterations must be non-negative");
    }
    const N = this.width * this.height;
    const L = this.labels;
    for (let iteration = 0; iteration < iterations; iteration++) {
      let changed = false;
      for (let p = 0; p < N; p++) {
        const current = labels[p] as number;
        let bestLabel = 0;
        let bestCost = this._localEnergy(p, 0, labels);
        for (let label = 1; label < L; label++) {
          const cost = this._localEnergy(p, label, labels);
          if (cost < bestCost) {
            bestCost = cost;
            bestLabel = label;
          }
        }
        if (bestLabel !== current) {
          labels[p] = bestLabel;
          changed = true;
        }
      }
      if (!changed) {
        break;
      }
    }
    return labels;
  }

  alphaExpansion(options: {
    cycles?: number;
    initial?: ArrayLike<number>;
  } = {}): Int32Array {
    if (this.pairwise.kind === "truncatedQuadratic") {
      throw new RangeError(
        "alpha expansion requires a metric pairwise model (truncatedQuadratic is not a metric)",
      );
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const cycles =
      options.cycles === undefined
        ? 10
        : assertInteger(options.cycles, "cycles");
    if (cycles < 0) {
      throw new RangeError("cycles must be non-negative");
    }
    const N = this.width * this.height;
    const L = this.labels;
    const labels =
      options.initial === undefined
        ? new Int32Array(N)
        : this._validateLabeling(options.initial);
    const model = this.pairwise;
    const unary = this._unary;
    const multipliers = this._multipliers;
    let currentEnergy = this.energy(labels);
    const D0 = new Float64Array(N);
    const D1 = new Float64Array(N);
    const candidate = new Int32Array(N);
    for (let cycle = 0; cycle < cycles; cycle++) {
      let changed = false;
      for (let alpha = 0; alpha < L; alpha++) {
        const graph = new GridMaxFlow(this.width, this.height, {
          connectivity: 4,
        });
        for (let p = 0; p < N; p++) {
          D0[p] = unary[p * L + (labels[p] as number)] as number;
          D1[p] = unary[p * L + alpha] as number;
        }
        for (let y = 0; y < this.height; y++) {
          for (let x = 0; x < this.width; x++) {
            const p = y * this.width + x;
            const a = labels[p] as number;
            if (x + 1 < this.width) {
              const q = p + 1;
              const b = labels[q] as number;
              const weight =
                model.weight * (multipliers[p * 2] as number);
              if (weight !== 0) {
                const e00 = weight * pairValue(model, a, b);
                const e10 = weight * pairValue(model, alpha, b);
                const e01 = weight * pairValue(model, a, alpha);
                let gap = e10 + e01 - e00;
                if (gap < 0) gap = 0;
                D1[p] = (D1[p] as number) - e01;
                D1[q] = (D1[q] as number) + (e01 - e00);
                graph.setEdge(x, y, 0, gap, 0);
              }
            }
            if (y + 1 < this.height) {
              const q = p + this.width;
              const b = labels[q] as number;
              const weight =
                model.weight * (multipliers[p * 2 + 1] as number);
              if (weight !== 0) {
                const e00 = weight * pairValue(model, a, b);
                const e10 = weight * pairValue(model, alpha, b);
                const e01 = weight * pairValue(model, a, alpha);
                let gap = e10 + e01 - e00;
                if (gap < 0) gap = 0;
                D1[p] = (D1[p] as number) - e01;
                D1[q] = (D1[q] as number) + (e01 - e00);
                graph.setEdge(x, y, 1, gap, 0);
              }
            }
          }
        }
        for (let y = 0; y < this.height; y++) {
          for (let x = 0; x < this.width; x++) {
            const p = y * this.width + x;
            const d0 = D0[p] as number;
            const d1 = D1[p] as number;
            const shift = Math.min(d0, d1);
            graph.setTerminals(x, y, d0 - shift, d1 - shift);
          }
        }
        graph.maxFlow();
        const sides = graph.labels();
        for (let p = 0; p < N; p++) {
          candidate[p] = sides[p] === 1 ? alpha : (labels[p] as number);
        }
        const energyAfter = this.energy(candidate);
        if (
          energyAfter <=
          currentEnergy + 1e-9 * Math.max(1, Math.abs(currentEnergy))
        ) {
          let differs = false;
          for (let p = 0; p < N; p++) {
            if (labels[p] !== candidate[p]) {
              differs = true;
            }
            labels[p] = candidate[p] as number;
          }
          currentEnergy = energyAfter;
          if (differs) {
            changed = true;
          }
        }
      }
      if (!changed) {
        break;
      }
    }
    return labels;
  }

  validate(): true | string {
    if (!Number.isInteger(this.width) || this.width < 1) {
      return "width must be a positive integer";
    }
    if (!Number.isInteger(this.height) || this.height < 1) {
      return "height must be a positive integer";
    }
    if (!Number.isInteger(this.labels) || this.labels < 1) {
      return "labels must be a positive integer";
    }
    const N = this.width * this.height;
    if (this._unary.length !== N * this.labels) {
      return "unary array has the wrong length";
    }
    for (let i = 0; i < this._unary.length; i++) {
      const value = this._unary[i] as number;
      if (!Number.isFinite(value)) {
        return `unary cost at index ${i} is not finite`;
      }
    }
    if (
      this.pairwise === null ||
      typeof this.pairwise !== "object" ||
      (this.pairwise.kind !== "potts" &&
        this.pairwise.kind !== "truncatedLinear" &&
        this.pairwise.kind !== "truncatedQuadratic")
    ) {
      return "pairwise model is invalid";
    }
    const weight = this.pairwise.weight;
    if (!Number.isFinite(weight) || weight < 0) {
      return "pairwise weight is invalid";
    }
    if (this.pairwise.kind !== "potts") {
      const truncation = this.pairwise.truncation;
      if (!Number.isFinite(truncation) || truncation <= 0) {
        return "pairwise truncation is invalid";
      }
    }
    if (this._edgeWeights !== undefined) {
      if (
        this._edgeWeights.width !== this.width ||
        this._edgeWeights.height !== this.height ||
        this._edgeWeights.channels !== 2
      ) {
        return "edgeWeights shape is invalid";
      }
      for (let y = 0; y < this.height; y++) {
        for (let x = 0; x < this.width; x++) {
          for (let c = 0; c < 2; c++) {
            const value = this._edgeWeights.get(x, y, c);
            if (!Number.isFinite(value) || value < 0) {
              return `edge weight at (${x}, ${y}) is invalid`;
            }
          }
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("GridMRF", {
      width: this.width,
      height: this.height,
      labels: this.labels,
      unary: Array.from(this._unary),
      pairwise: { ...this.pairwise },
      edgeWeights:
        this._edgeWeights === undefined
          ? null
          : JSON.parse(this._edgeWeights.serialize()) as unknown,
    });
  }

  static deserialize(json: unknown): GridMRF {
    const record: SerializedRecord = parseSerialized(json, "GridMRF");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    const labels = readInteger(record, "labels");
    const unaryRaw = readArray(record, "unary");
    const pairwiseRaw = record.pairwise;
    if (pairwiseRaw === null || typeof pairwiseRaw !== "object") {
      throw new TypeError("pairwise must be an object");
    }
    const kind = readString(
      pairwiseRaw as Record<string, unknown>,
      "kind",
    );
    const weight = readNumberValue(
      (pairwiseRaw as Record<string, unknown>).weight,
      "pairwise.weight",
    );
    let pairwise: PairwiseModel;
    if (kind === "potts") {
      pairwise = { kind, weight };
    } else if (kind === "truncatedLinear" || kind === "truncatedQuadratic") {
      const truncation = readNumberValue(
        (pairwiseRaw as Record<string, unknown>).truncation,
        "pairwise.truncation",
      );
      pairwise = { kind, weight, truncation };
    } else {
      throw new TypeError("pairwise kind is invalid");
    }
    if (unaryRaw.length !== width * height * labels) {
      throw new TypeError(
        `unary must have length ${width * height * labels}`,
      );
    }
    const unary = new Float32Array(unaryRaw.length);
    for (let i = 0; i < unaryRaw.length; i++) {
      unary[i] = readNumberValue(unaryRaw[i], `unary[${i}]`);
    }
    let edgeWeights: Raster | undefined;
    if (record.edgeWeights !== null && record.edgeWeights !== undefined) {
      edgeWeights = Raster.deserialize(record.edgeWeights);
    }
    const mrf = new GridMRF({
      width,
      height,
      labels,
      unary,
      pairwise,
      edgeWeights,
    });
    if (mrf.validate() !== true) {
      throw new TypeError("serialized grid MRF is malformed");
    }
    return mrf;
  }
}
