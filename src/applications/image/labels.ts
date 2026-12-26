import {
  parseSerialized,
  readInteger,
  readArray,
  serializeRecord,
} from "../../core/index.ts";
import { UnionFind } from "../../sets/index.ts";
import { BinaryImage } from "./binary-image.ts";
import {
  readConnectivity,
  requireDimensions,
  requireInteger,
} from "./helpers.ts";
import type {
  ComponentOptions,
  ConnectedComponent,
  PixelBounds,
} from "./types.ts";

function readLabelWidthHeight(width: number, height: number): void {
  requireDimensions(width, height);
}

function computeStats(
  width: number,
  height: number,
  data: Int32Array,
):
  | {
    readonly count: number;
    readonly sizes: number[];
    readonly bounds: Array<PixelBounds | undefined>;
    readonly centroids: Array<readonly [number, number] | undefined>;
  }
  | string {
  const total = width * height;
  if (data.length !== total) {
    return "label data length does not match width * height";
  }
  let count = 0;
  for (let index = 0; index < total; index++) {
    const value = data[index] as number;
    if (!Number.isInteger(value) || value < 0) {
      return "labels must be non-negative integers";
    }
    if (value > count) {
      count = value;
    }
  }
  const sizes = new Array<number>(count + 1).fill(0);
  const bounds = new Array<PixelBounds | undefined>(count + 1);
  const sumsX = new Float64Array(count + 1);
  const sumsY = new Float64Array(count + 1);
  const minX = new Array<number>(count + 1).fill(width);
  const minY = new Array<number>(count + 1).fill(height);
  const maxX = new Array<number>(count + 1).fill(-1);
  const maxY = new Array<number>(count + 1).fill(-1);
  for (let y = 0; y < height; y++) {
    const offset = y * width;
    for (let x = 0; x < width; x++) {
      const label = data[offset + x] as number;
      sizes[label] = (sizes[label] as number) + 1;
      if (label !== 0) {
        sumsX[label] = (sumsX[label] as number) + x;
        sumsY[label] = (sumsY[label] as number) + y;
        if (x < (minX[label] as number)) minX[label] = x;
        if (x > (maxX[label] as number)) maxX[label] = x;
        if (y < (minY[label] as number)) minY[label] = y;
        if (y > (maxY[label] as number)) maxY[label] = y;
      }
    }
  }
  const centroids = new Array<readonly [number, number] | undefined>(count + 1);
  for (let label = 1; label <= count; label++) {
    if ((sizes[label] as number) === 0) {
      return `label ${label} is missing from the image`;
    }
    bounds[label] = {
      minX: minX[label] as number,
      minY: minY[label] as number,
      maxX: maxX[label] as number,
      maxY: maxY[label] as number,
    };
    const size = sizes[label] as number;
    centroids[label] = [
      (sumsX[label] as number) / size,
      (sumsY[label] as number) / size,
    ];
  }
  return { count, sizes, bounds, centroids };
}

/**
 * Dense integer label image: 0 is background and positive labels are connected components.
 * Labels are contiguous in `1..count`, every one is present, and component statistics (sizes,
 * inclusive bounding boxes, centroids) are cached.
 */
export class LabelImage {
  readonly width: number;
  readonly height: number;
  readonly count: number;
  private readonly data: Int32Array;
  private readonly _sizes: number[];
  private readonly _bounds: Array<PixelBounds | undefined>;
  private readonly _centroids: Array<readonly [number, number] | undefined>;

  /** O(W·H): validates labels and computes component statistics. */
  constructor(width: number, height: number, labels: Int32Array) {
    readLabelWidthHeight(width, height);
    if (!(labels instanceof Int32Array)) {
      throw new TypeError("labels must be an Int32Array");
    }
    const stats = computeStats(width, height, labels);
    if (typeof stats === "string") {
      throw new RangeError(stats);
    }
    this.width = width;
    this.height = height;
    this.count = stats.count;
    this.data = Int32Array.from(labels);
    this._sizes = stats.sizes;
    this._bounds = stats.bounds;
    this._centroids = stats.centroids;
  }

  /** O(W·H): builds a label image from a flat array, typed array, or row matrix. */
  static fromLabels(
    labels: ArrayLike<number> | ReadonlyArray<ReadonlyArray<number>>,
    width: number,
    height: number,
  ): LabelImage {
    requireDimensions(width, height);
    const total = width * height;
    const data = new Int32Array(total);
    if (
      Array.isArray(labels) &&
      labels.length > 0 &&
      Array.isArray(labels[0])
    ) {
      if (labels.length !== height) {
        throw new RangeError("row count must equal height");
      }
      for (let y = 0; y < height; y++) {
        const row = labels[y] as ReadonlyArray<number>;
        if (!Array.isArray(row) || row.length !== width) {
          throw new RangeError("each row must have length width");
        }
        for (let x = 0; x < width; x++) {
          const value = row[x] as number;
          if (!Number.isInteger(value) || value < 0) {
            throw new RangeError("labels must be non-negative integers");
          }
          data[y * width + x] = value;
        }
      }
      return new LabelImage(width, height, data);
    }
    const flat = labels as ArrayLike<number>;
    if (flat.length !== total) {
      throw new RangeError("labels length must equal width * height");
    }
    for (let index = 0; index < total; index++) {
      const value = flat[index] as number;
      if (!Number.isInteger(value) || value < 0) {
        throw new RangeError("labels must be non-negative integers");
      }
      data[index] = value;
    }
    return new LabelImage(width, height, data);
  }

  /** O(W·H): total pixel count (width * height). */
  get size(): number {
    return this.width * this.height;
  }

  /** O(1): pixel label at `(x, y)`, or undefined outside the image. */
  labelAt(x: number, y: number): number | undefined {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return undefined;
    }
    return this.data[y * this.width + x];
  }

  /** Alias for {@link labelAt}. */
  get(x: number, y: number): number | undefined {
    return this.labelAt(x, y);
  }

  /** O(W·H): copy of all labels in row-major order. */
  toArray(): Int32Array {
    return Int32Array.from(this.data);
  }

  /** O(n): copy of component sizes; index 0 counts background pixels. */
  get sizes(): number[] {
    return this._sizes.slice();
  }

  /** O(1): size of label 0 (background) or 1..count, or undefined when out of range. */
  sizeOf(label: number): number | undefined {
    if (!Number.isInteger(label) || label < 0 || label > this.count) {
      return undefined;
    }
    return this._sizes[label];
  }

  /** O(1): inclusive bounding box of a component label, or undefined for 0/invalid labels. */
  boundingBoxOf(label: number): PixelBounds | undefined {
    if (!Number.isInteger(label) || label < 1 || label > this.count) {
      return undefined;
    }
    const bounds = this._bounds[label];
    return bounds === undefined ? undefined : { ...bounds };
  }

  /** O(1): arithmetic centroid of a component's pixel coordinates. */
  centroidOf(label: number): readonly [number, number] | undefined {
    if (!Number.isInteger(label) || label < 1 || label > this.count) {
      return undefined;
    }
    const centroid = this._centroids[label];
    return centroid === undefined ? undefined : [centroid[0], centroid[1]];
  }

  /** O(count): component summaries ordered by ascending label. */
  components(): ConnectedComponent[] {
    const result: ConnectedComponent[] = [];
    for (let label = 1; label <= this.count; label++) {
      result.push({
        label,
        size: this._sizes[label] as number,
        bounds: { ...(this._bounds[label] as PixelBounds) },
        centroid: [
          (this._centroids[label] as readonly [number, number])[0],
          (this._centroids[label] as readonly [number, number])[1],
        ],
      });
    }
    return result;
  }

  /**
   * O(W·H): binary mask of all foreground labels (`undefined`) or of one exact label. Label 0
   * selects background pixels; labels above `count` produce an empty mask.
   */
  mask(label?: number): BinaryImage {
    const target = label ?? 0;
    if (!Number.isInteger(target) || target < 0) {
      throw new RangeError("label must be a non-negative integer");
    }
    const bits = new Uint8Array(this.width * this.height);
    if (label === undefined) {
      for (let index = 0; index < bits.length; index++) {
        if ((this.data[index] as number) !== 0) {
          bits[index] = 1;
        }
      }
    } else {
      for (let index = 0; index < bits.length; index++) {
        if ((this.data[index] as number) === target) {
          bits[index] = 1;
        }
      }
    }
    return new BinaryImage(this.width, this.height, bits);
  }

  /** O(W·H): binary foreground mask. */
  toBinaryImage(): BinaryImage {
    return this.mask();
  }

  /** O(W·H): verifies cached component statistics against the label array. */
  validate(): true | string {
    const stats = computeStats(this.width, this.height, this.data);
    if (typeof stats === "string") {
      return stats;
    }
    if (stats.count !== this.count) {
      return "component count does not match labels";
    }
    for (let label = 0; label <= this.count; label++) {
      if (stats.sizes[label] !== this._sizes[label]) {
        return "component sizes do not match labels";
      }
      if (label === 0) {
        continue;
      }
      const expected = stats.bounds[label] as PixelBounds;
      const actual = this._bounds[label] as PixelBounds;
      if (
        expected.minX !== actual.minX ||
        expected.minY !== actual.minY ||
        expected.maxX !== actual.maxX ||
        expected.maxY !== actual.maxY
      ) {
        return "component bounds do not match labels";
      }
      const expectedCentroid = stats.centroids[label] as readonly [number, number];
      const actualCentroid = this._centroids[label] as readonly [number, number];
      if (
        expectedCentroid[0] !== actualCentroid[0] ||
        expectedCentroid[1] !== actualCentroid[1]
      ) {
        return "component centroids do not match labels";
      }
    }
    return true;
  }

  /** O(W·H): serializes dimensions and labels. */
  serialize(): string {
    return serializeRecord("LabelImage", {
      width: this.width,
      height: this.height,
      labels: Array.from(this.data),
    });
  }

  /** O(W·H): restores a validated label image. */
  static deserialize(json: unknown): LabelImage {
    const record = parseSerialized(json, "LabelImage");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    requireDimensions(width, height);
    const labels = readArray(record, "labels");
    if (labels.length !== width * height) {
      throw new TypeError("labels length does not match width * height");
    }
    const data = new Int32Array(labels.length);
    for (let index = 0; index < labels.length; index++) {
      const value = labels[index];
      if (
        typeof value !== "number" ||
        !Number.isInteger(value) ||
        value < 0
      ) {
        throw new TypeError(`labels[${index}] must be a non-negative integer`);
      }
      data[index] = value;
    }
    return new LabelImage(width, height, data);
  }

  /** O(W·H): true when both label images have identical dimensions and labels. */
  equals(other: LabelImage): boolean {
    if (
      !(other instanceof LabelImage) ||
      other.width !== this.width ||
      other.height !== this.height
    ) {
      return false;
    }
    for (let index = 0; index < this.data.length; index++) {
      if ((this.data[index] as number) !== (other.data[index] as number)) {
        return false;
      }
    }
    return true;
  }
}

/** O(W·H·α): two-pass union-find connected-component labeling of a binary grid. */
export function labelBits(
  width: number,
  height: number,
  bits: Uint8Array,
  options?: ComponentOptions,
): LabelImage {
  const connectivity = readConnectivity(options?.connectivity, 4);
  const total = width * height;
  const provisional = new Int32Array(total);
  const unionFind = new UnionFind<number>();
  let next = 0;
  const neighborLabels: number[] = [];

  for (let y = 0; y < height; y++) {
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const index = rowOffset + x;
      if (bits[index] !== 1) {
        continue;
      }
      neighborLabels.length = 0;
      if (x > 0) {
        const label = provisional[index - 1] as number;
        if (label !== 0) neighborLabels.push(label);
      }
      if (y > 0) {
        const up = index - width;
        const upLabel = provisional[up] as number;
        if (upLabel !== 0) neighborLabels.push(upLabel);
        if (connectivity === 8) {
          if (x > 0) {
            const upLeft = provisional[up - 1] as number;
            if (upLeft !== 0) neighborLabels.push(upLeft);
          }
          if (x + 1 < width) {
            const upRight = provisional[up + 1] as number;
            if (upRight !== 0) neighborLabels.push(upRight);
          }
        }
      }
      if (neighborLabels.length === 0) {
        next++;
        unionFind.makeSet(next);
        provisional[index] = next;
        continue;
      }
      let smallest = neighborLabels[0] as number;
      for (let i = 1; i < neighborLabels.length; i++) {
        const label = neighborLabels[i] as number;
        if (label < smallest) {
          smallest = label;
        }
      }
      for (let i = 0; i < neighborLabels.length; i++) {
        const label = neighborLabels[i] as number;
        if (label !== smallest) {
          unionFind.union(smallest, label);
        }
      }
      provisional[index] = smallest;
    }
  }

  const final = new Int32Array(total);
  const rootToLabel = new Map<number, number>();
  let count = 0;
  for (let index = 0; index < total; index++) {
    const label = provisional[index] as number;
    if (label === 0) {
      continue;
    }
    const root = unionFind.find(label);
    let finalLabel = rootToLabel.get(root);
    if (finalLabel === undefined) {
      count++;
      finalLabel = count;
      rootToLabel.set(root, finalLabel);
    }
    final[index] = finalLabel;
  }
  return new LabelImage(width, height, final);
}
