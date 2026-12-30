import {
  parseSerialized,
  readArray,
  readInteger,
  readNumberValue,
  serializeRecord,
  type Serializable,
  type SerializedRecord,
} from "../core/index.ts";
import { assertPositiveInteger } from "../core/raster.ts";
import { BinaryHeap } from "../heaps/binary-heap.ts";

export interface HoughAxis {
  min: number;
  max: number;
  bins: number;
}

export interface HoughPeak {
  bin: number;
  parameters: Float64Array;
  votes: number;
}

function assertFinite(value: unknown, name: string): number {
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

function normalizeAxes(axes: ReadonlyArray<HoughAxis>): {
  axes: HoughAxis[];
  count: number;
  totalBins: number;
  strides: Int32Array;
} {
  if (!Array.isArray(axes)) {
    throw new TypeError("axes must be an array");
  }
  if (axes.length < 1) {
    throw new RangeError("axes must have at least one dimension");
  }
  const normalized: HoughAxis[] = [];
  let total = 1;
  for (let i = 0; i < axes.length; i++) {
    const axis = axes[i];
    if (axis === null || typeof axis !== "object") {
      throw new TypeError(`axes[${i}] must be an object`);
    }
    const min = assertFinite(axis.min, `axes[${i}].min`);
    const max = assertFinite(axis.max, `axes[${i}].max`);
    if (max <= min) {
      throw new RangeError(`axes[${i}].max must be greater than min`);
    }
    const bins = assertPositiveInteger(axis.bins, `axes[${i}].bins`);
    normalized.push({ min, max, bins });
    total *= bins;
    if (total > 2 ** 26) {
      throw new RangeError("total bins must not exceed 2^26");
    }
  }
  const dimensions = normalized.length;
  const strides = new Int32Array(dimensions);
  let stride = 1;
  for (let i = dimensions - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= (normalized[i] as HoughAxis).bins;
  }
  return {
    axes: normalized,
    count: dimensions,
    totalBins: total,
    strides,
  };
}

export class HoughAccumulator implements Serializable {
  readonly dimensions: number;
  readonly data: Float64Array;
  private readonly _axes: HoughAxis[];
  private readonly _totalBins: number;
  private readonly _strides: Int32Array;

  constructor(axes: ReadonlyArray<HoughAxis>) {
    const normalized = normalizeAxes(axes);
    this._axes = normalized.axes;
    this.dimensions = normalized.count;
    this._totalBins = normalized.totalBins;
    this._strides = normalized.strides;
    this.data = new Float64Array(this._totalBins);
  }

  private _readParameters(parameters: ArrayLike<number>): number[] {
    if (
      parameters === null ||
      (typeof parameters !== "object" && typeof parameters !== "function") ||
      typeof (parameters as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("parameters must be an array-like of numbers");
    }
    if (parameters.length !== this.dimensions) {
      throw new RangeError(
        `parameters must have length ${this.dimensions}`,
      );
    }
    const values = new Array<number>(this.dimensions);
    for (let i = 0; i < this.dimensions; i++) {
      values[i] = assertFinite(parameters[i], `parameters[${i}]`);
    }
    return values;
  }

  private _readWeight(weight: unknown): number {
    if (weight === undefined) {
      return 1;
    }
    return assertFinite(weight, "weight");
  }

  private _axisCoordinate(
    axis: HoughAxis,
    value: number,
  ): { bin: number; fraction: number } | undefined {
    if (value < axis.min || value >= axis.max) {
      return undefined;
    }
    const scaled =
      ((value - axis.min) / (axis.max - axis.min)) * axis.bins;
    let bin = Math.floor(scaled);
    if (bin >= axis.bins) {
      bin = axis.bins - 1;
    }
    if (bin < 0) {
      return undefined;
    }
    let fraction = scaled - bin;
    if (fraction < 0) fraction = 0;
    if (fraction > 1) fraction = 1;
    return { bin, fraction };
  }

  binOf(parameters: ArrayLike<number>): number | undefined {
    const values = this._readParameters(parameters);
    let linear = 0;
    for (let i = 0; i < this.dimensions; i++) {
      const axis = this._axes[i] as HoughAxis;
      const coordinate = this._axisCoordinate(axis, values[i] as number);
      if (coordinate === undefined) {
        return undefined;
      }
      linear = linear * axis.bins + coordinate.bin;
    }
    return linear;
  }

  private _decodeCoordinates(bin: number): Int32Array {
    const coordinates = new Int32Array(this.dimensions);
    for (let i = this.dimensions - 1; i >= 0; i--) {
      const axis = this._axes[i] as HoughAxis;
      coordinates[i] = bin % axis.bins;
      bin = Math.floor(bin / axis.bins);
    }
    return coordinates;
  }

  centreOf(bin: number): Float64Array {
    const index = assertInteger(bin, "bin");
    if (index < 0 || index >= this._totalBins) {
      throw new RangeError("bin is out of range");
    }
    const coordinates = this._decodeCoordinates(index);
    const centre = new Float64Array(this.dimensions);
    for (let i = 0; i < this.dimensions; i++) {
      const axis = this._axes[i] as HoughAxis;
      centre[i] =
        axis.min +
        ((coordinates[i] as number) + 0.5) *
          ((axis.max - axis.min) / axis.bins);
    }
    return centre;
  }

  vote(parameters: ArrayLike<number>, weight?: number): boolean {
    const values = this._readParameters(parameters);
    const amount = this._readWeight(weight);
    let linear = 0;
    for (let i = 0; i < this.dimensions; i++) {
      const axis = this._axes[i] as HoughAxis;
      const coordinate = this._axisCoordinate(axis, values[i] as number);
      if (coordinate === undefined) {
        return false;
      }
      linear = linear * axis.bins + coordinate.bin;
    }
    const next = (this.data[linear] as number) + amount;
    if (!Number.isFinite(next)) {
      throw new RangeError("accumulator value would not be finite");
    }
    this.data[linear] = next;
    return true;
  }

  voteBilinear(parameters: ArrayLike<number>, weight?: number): boolean {
    const values = this._readParameters(parameters);
    const amount = this._readWeight(weight);
    const bins: number[] = new Array<number>(this.dimensions);
    const fractions: number[] = new Array<number>(this.dimensions);
    for (let i = 0; i < this.dimensions; i++) {
      const axis = this._axes[i] as HoughAxis;
      const coordinate = this._axisCoordinate(axis, values[i] as number);
      if (coordinate === undefined) {
        return false;
      }
      bins[i] = coordinate.bin;
      fractions[i] = coordinate.fraction;
    }
    const planned: Array<[number, number]> = [];
    const distribute = (axis: number, linear: number, factor: number): void => {
      if (factor === 0) {
        return;
      }
      if (axis === this.dimensions) {
        planned.push([linear, amount * factor]);
        return;
      }
      const axisBins = (this._axes[axis] as HoughAxis).bins;
      const bin = bins[axis] as number;
      const fraction = fractions[axis] as number;
      const nextBin = Math.min(axisBins - 1, bin + 1);
      if (nextBin === bin) {
        distribute(axis + 1, linear * axisBins + bin, factor);
      } else {
        distribute(axis + 1, linear * axisBins + bin, factor * (1 - fraction));
        distribute(axis + 1, linear * axisBins + nextBin, factor * fraction);
      }
    };
    distribute(0, 0, 1);
    for (const [bin, addition] of planned) {
      const next = (this.data[bin] as number) + addition;
      if (!Number.isFinite(next)) {
        throw new RangeError("accumulator value would not be finite");
      }
    }
    for (const [bin, addition] of planned) {
      this.data[bin] = (this.data[bin] as number) + addition;
    }
    return true;
  }

  private _isLocalMaximum(
    bin: number,
    coordinates: Int32Array,
    votes: number,
    offsets: ReadonlyArray<{ deltas: Int32Array; linear: number }>,
  ): boolean {
    for (const offset of offsets) {
      let inside = true;
      for (let i = 0; i < this.dimensions; i++) {
        const coordinate =
          (coordinates[i] as number) + (offset.deltas[i] as number);
        const axisBins = (this._axes[i] as HoughAxis).bins;
        if (coordinate < 0 || coordinate >= axisBins) {
          inside = false;
          break;
        }
      }
      if (!inside) {
        continue;
      }
      const neighbour = this.data[bin + offset.linear] as number;
      if (neighbour > votes) {
        return false;
      }
    }
    return true;
  }

  peaks(options: {
    k: number;
    threshold?: number;
    suppressionRadius?: number;
  }): HoughPeak[] {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const k = assertInteger(options.k, "k");
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    const threshold =
      options.threshold === undefined
        ? 0
        : assertFinite(options.threshold, "threshold");
    const suppressionRadius =
      options.suppressionRadius === undefined
        ? 0
        : assertFinite(options.suppressionRadius, "suppressionRadius");
    if (suppressionRadius < 0) {
      throw new RangeError("suppressionRadius must be non-negative");
    }
    if (k === 0) {
      return [];
    }
    const offsets: Array<{ deltas: Int32Array; linear: number }> = [];
    const deltas = new Int32Array(this.dimensions);
    const buildOffsets = (axis: number, linear: number, nonzero: boolean): void => {
      if (axis === this.dimensions) {
        if (nonzero) {
          offsets.push({
            deltas: deltas.slice(),
            linear,
          });
        }
        return;
      }
      const stride = this._strides[axis] as number;
      for (let delta = -1; delta <= 1; delta++) {
        deltas[axis] = delta;
        buildOffsets(
          axis + 1,
          linear + delta * stride,
          nonzero || delta !== 0,
        );
      }
    };
    buildOffsets(0, 0, false);

    const candidates: Array<{ bin: number; votes: number }> = [];
    for (let bin = 0; bin < this._totalBins; bin++) {
      const votes = this.data[bin] as number;
      if (votes <= 0 || votes < threshold) {
        continue;
      }
      const coordinates = this._decodeCoordinates(bin);
      if (this._isLocalMaximum(bin, coordinates, votes, offsets)) {
        candidates.push({ bin, votes });
      }
    }
    if (candidates.length === 0) {
      return [];
    }
    const compare = (
      a: { bin: number; votes: number },
      b: { bin: number; votes: number },
    ): number => {
      if (a.votes !== b.votes) {
        return b.votes - a.votes;
      }
      return a.bin - b.bin;
    };
    const heap = new BinaryHeap<{ bin: number; votes: number }>(compare);
    heap.build(candidates);
    const accepted: Array<{ bin: number; votes: number; coordinates: Int32Array }> =
      [];
    const result: HoughPeak[] = [];
    while (result.length < k) {
      const candidate = heap.pop();
      if (candidate === undefined) {
        break;
      }
      const coordinates = this._decodeCoordinates(candidate.bin);
      let suppressed = false;
      if (suppressionRadius > 0) {
        for (const other of accepted) {
          let distance = 0;
          for (let i = 0; i < this.dimensions; i++) {
            const delta = Math.abs(
              (coordinates[i] as number) - (other.coordinates[i] as number),
            );
            if (delta > distance) {
              distance = delta;
            }
          }
          if (distance <= suppressionRadius) {
            suppressed = true;
            break;
          }
        }
      }
      if (suppressed) {
        continue;
      }
      accepted.push({
        bin: candidate.bin,
        votes: candidate.votes,
        coordinates,
      });
      result.push({
        bin: candidate.bin,
        parameters: this.centreOf(candidate.bin),
        votes: candidate.votes,
      });
    }
    return result;
  }

  clear(): void {
    this.data.fill(0);
  }

  validate(): true | string {
    if (!Number.isInteger(this.dimensions) || this.dimensions < 1) {
      return "dimensions must be a positive integer";
    }
    if (this._axes.length !== this.dimensions) {
      return "axes length does not match dimensions";
    }
    let total = 1;
    for (let i = 0; i < this.dimensions; i++) {
      const axis = this._axes[i] as HoughAxis;
      if (
        !Number.isFinite(axis.min) ||
        !Number.isFinite(axis.max) ||
        axis.max <= axis.min ||
        !Number.isInteger(axis.bins) ||
        axis.bins < 1
      ) {
        return `axis ${i} is invalid`;
      }
      total *= axis.bins;
      if (total > 2 ** 26) {
        return "total bins exceed 2^26";
      }
    }
    if (this._totalBins !== total) {
      return "total bin count does not match axes";
    }
    if (!(this.data instanceof Float64Array)) {
      return "data must be a Float64Array";
    }
    if (this.data.length !== total) {
      return `data must have length ${total}`;
    }
    for (let i = 0; i < total; i++) {
      if (!Number.isFinite(this.data[i] as number)) {
        return `votes at bin ${i} is not finite`;
      }
    }
    return true;
  }

  serialize(): string {
    const entries: Array<[number, number]> = [];
    for (let bin = 0; bin < this._totalBins; bin++) {
      const votes = this.data[bin] as number;
      if (votes !== 0) {
        entries.push([bin, votes]);
      }
    }
    return serializeRecord("HoughAccumulator", {
      axes: this._axes.map((axis) => ({
        min: axis.min,
        max: axis.max,
        bins: axis.bins,
      })),
      entries,
    });
  }

  static deserialize(json: unknown): HoughAccumulator {
    const record: SerializedRecord = parseSerialized(json, "HoughAccumulator");
    const axesRaw = readArray(record, "axes");
    const axes: HoughAxis[] = [];
    for (let i = 0; i < axesRaw.length; i++) {
      const axisRaw = axesRaw[i];
      if (axisRaw === null || typeof axisRaw !== "object" || Array.isArray(axisRaw)) {
        throw new TypeError(`axes[${i}] must be an object`);
      }
      const axisRecord = axisRaw as Record<string, unknown>;
      axes.push({
        min: readNumberValue(axisRecord.min, `axes[${i}].min`),
        max: readNumberValue(axisRecord.max, `axes[${i}].max`),
        bins: readInteger(axisRecord, "bins"),
      });
    }
    const accumulator = new HoughAccumulator(axes);
    const entriesRaw = readArray(record, "entries");
    const seen = new Set<number>();
    for (let i = 0; i < entriesRaw.length; i++) {
      const entry = entriesRaw[i];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError(`entries[${i}] must be a [bin, votes] pair`);
      }
      const bin = readInteger(
        { bin: entry[0] } as Record<string, unknown>,
        "bin",
      );
      if (bin < 0 || bin >= accumulator._totalBins) {
        throw new TypeError(`entries[${i}] bin is out of range`);
      }
      if (seen.has(bin)) {
        throw new TypeError(`entries[${i}] duplicates bin ${bin}`);
      }
      seen.add(bin);
      const votes = readNumberValue(entry[1], `entries[${i}] votes`);
      if (votes === 0) {
        throw new TypeError(`entries[${i}] votes must be non-zero`);
      }
      accumulator.data[bin] = votes;
    }
    if (accumulator.validate() !== true) {
      throw new TypeError("serialized Hough accumulator is malformed");
    }
    return accumulator;
  }
}
