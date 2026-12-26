import {
  ContainerBase,
  parseSerialized,
  readInteger,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { BitSet } from "../../sets/index.ts";
import { distanceTransformBits } from "./distance.ts";
import { floodFillBits } from "./flood-fill.ts";
import {
  readBit,
  readPixelInput,
  requireDimensions,
  requireInteger,
  normalizeBits,
} from "./helpers.ts";
import { labelBits, LabelImage } from "./labels.ts";
import { morphologyBits } from "./morphology.ts";
import { RegionQuadtree } from "./region-quadtree.ts";
import { RunLengthImage } from "./run-length.ts";
import type { LinearQuadtreeImage } from "./linear-quadtree.ts";
import type {
  Bit,
  ComponentOptions,
  DistanceTransformOptions,
  FloodFillOptions,
  ImageMoments,
  MorphologyKernel,
  PixelBounds,
  PixelInput,
} from "./types.ts";

/** Accepted binary pixel sources for {@link BinaryImage.fromBits}. */
export type BinaryBitsInput =
  | Uint8Array
  | ArrayLike<boolean | number>
  | ReadonlyArray<ReadonlyArray<boolean | number>>
  | BitSet
  | string;

/** Result of a scanline flood fill, including frontier accounting. */
export interface FloodFillResult {
  readonly image: BinaryImage;
  readonly filled: number;
  readonly spans: number;
  readonly target: Bit;
  readonly value: Bit;
}

function readFloodArguments(
  first: number | PixelInput,
  second: number | FloodFillOptions | undefined,
  third: FloodFillOptions | undefined,
): { x: number; y: number; options: FloodFillOptions | undefined } {
  if (typeof first === "number") {
    if (typeof second !== "number") {
      throw new TypeError("y must be a number when x is passed first");
    }
    return { x: first, y: second, options: third };
  }
  if (
    second !== undefined &&
    (typeof second !== "object" || second === null || Array.isArray(second))
  ) {
    throw new TypeError("flood fill options must be an object");
  }
  const [x, y] = readPixelInput(first);
  return { x, y, options: second as FloodFillOptions | undefined };
}

function requireCompatible(a: BinaryImage, b: BinaryImage): void {
  if (!(b instanceof BinaryImage)) {
    throw new TypeError("operand must be a BinaryImage");
  }
  if (a.width !== b.width || a.height !== b.height) {
    throw new RangeError("binary images must have the same dimensions");
  }
}

/**
 * Dense binary image backed by one 0/1 byte per pixel (row-major). It implements the common
 * container surface over its boolean pixels and offers boolean algebra, geometric transforms,
 * scanline flood fill, connected-component labeling, distance transforms, bit-packed morphology,
 * and conversions to region-quadtree, linear-quadtree, and run-length representations.
 */
export class BinaryImage extends ContainerBase<boolean> {
  readonly width: number;
  readonly height: number;
  private readonly data: Uint8Array;

  /** O(W·H): validates dimensions and copies the pixel source. */
  constructor(width: number, height: number, bits?: BinaryBitsInput) {
    super();
    requireDimensions(width, height);
    this.width = width;
    this.height = height;
    this.data = normalizeBits(bits, width, height);
    this._size = width * height;
  }

  /** O(W·H): constructs an image from flat bits, a BitSet, a row matrix, or a bit string. */
  static fromBits(
    bits: BinaryBitsInput,
    width: number,
    height: number,
  ): BinaryImage {
    return new BinaryImage(width, height, bits);
  }

  /** O(W·H): constructs an image from text rows (`#`/`1` = set, `.`/`0` = unset). */
  static fromRows(rows: ReadonlyArray<string>): BinaryImage {
    if (!Array.isArray(rows) || rows.length === 0) {
      throw new RangeError("rows must be a non-empty array of strings");
    }
    const height = rows.length;
    const width = (rows[0] as string).length;
    if (width === 0) {
      throw new RangeError("rows must be non-empty");
    }
    for (const row of rows) {
      if (typeof row !== "string" || row.length !== width) {
        throw new RangeError("all rows must be strings of equal length");
      }
    }
    const bits = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      const row = rows[y] as string;
      for (let x = 0; x < width; x++) {
        const character = row[x];
        if (character === "#" || character === "1") {
          bits[y * width + x] = 1;
        } else if (character === "." || character === "0") {
          continue;
        } else {
          throw new TypeError("row characters must be #, 1, ., or 0");
        }
      }
    }
    return new BinaryImage(width, height, bits);
  }

  /** O(W·H): materializes a region quadtree as a dense image. */
  static fromQuadtree(tree: RegionQuadtree): BinaryImage {
    return tree.toBinaryImage();
  }

  /** O(W·H): materializes a run-length image as a dense image. */
  static fromRunLength(image: RunLengthImage): BinaryImage {
    return image.toBinaryImage();
  }

  /** O(W·H): builds the mask of foreground labels or one label. */
  static fromLabels(labels: LabelImage, label?: number): BinaryImage {
    return labels.mask(label);
  }

  /** O(W·H): restores a validated binary image. */
  static deserialize(json: unknown): BinaryImage {
    const record = parseSerialized(json, "BinaryImage");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    requireDimensions(width, height);
    const bits = readString(record, "bits");
    if (bits.length !== width * height) {
      throw new TypeError("bits length does not match width * height");
    }
    const data = new Uint8Array(bits.length);
    for (let index = 0; index < bits.length; index++) {
      const character = bits[index];
      if (character === "1") {
        data[index] = 1;
      } else if (character === "0") {
        continue;
      } else {
        throw new TypeError("bits must contain only 0 and 1");
      }
    }
    return new BinaryImage(width, height, data);
  }

  /** O(W·H): row-major boolean copy of every pixel. */
  toArray(): boolean[] {
    const values = new Array<boolean>(this.data.length);
    for (let index = 0; index < this.data.length; index++) {
      values[index] = this.data[index] === 1;
    }
    return values;
  }

  /** O(W·H) snapshot iterator; throws ConcurrentModificationError after mutation. */
  [Symbol.iterator](): IterableIterator<boolean> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(W·H): boolean pixel at `(x, y)`, or undefined outside the image. */
  get(x: number, y: number): boolean | undefined {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return undefined;
    }
    return this.data[y * this.width + x] === 1;
  }

  /** O(1): 0/1 pixel at `(x, y)`; throws RangeError outside the image. */
  bitAt(x: number, y: number): Bit {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      throw new RangeError("pixel is outside the image");
    }
    return (this.data[y * this.width + x] as number) as Bit;
  }

  /** O(1): sets a pixel and returns whether it changed. Throws outside the image. */
  set(x: number, y: number, value: boolean | Bit = true): boolean {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      throw new RangeError("pixel is outside the image");
    }
    const bit = readBit(value, "pixel");
    const index = y * this.width + x;
    if (this.data[index] === bit) {
      return false;
    }
    this.data[index] = bit;
    this.touch();
    return true;
  }

  /** O(1): flips one pixel and returns its new 0/1 value. */
  toggle(x: number, y: number): Bit {
    requireInteger(x, "x");
    requireInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      throw new RangeError("pixel is outside the image");
    }
    const index = y * this.width + x;
    const next: Bit = this.data[index] === 1 ? 0 : 1;
    this.data[index] = next;
    this.touch();
    return next;
  }

  /** O(W·H): sets every pixel to `value` (default true); returns this image. */
  fill(value: boolean | Bit = true): this {
    const bit = readBit(value, "fill value");
    this.data.fill(bit);
    this.touch();
    return this;
  }

  /** O(W·H): clears every pixel to 0. */
  clear(): void {
    this.data.fill(0);
    this.touch();
  }

  /** O(W·H): counts pixels equal to `value` (default counts set pixels). */
  count(value: boolean | Bit = true): number {
    const bit = readBit(value, "value");
    let total = 0;
    for (let index = 0; index < this.data.length; index++) {
      if (this.data[index] === bit) {
        total++;
      }
    }
    return total;
  }

  /** O(W·H): number of foreground (1) pixels. */
  get ones(): number {
    return this.count(1);
  }

  /** O(W·H): inclusive bounding box of set pixels, or undefined for an empty image. */
  boundingBox(): PixelBounds | undefined {
    let minX = this.width;
    let minY = this.height;
    let maxX = -1;
    let maxY = -1;
    for (let y = 0; y < this.height; y++) {
      const offset = y * this.width;
      for (let x = 0; x < this.width; x++) {
        if (this.data[offset + x] === 1) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    return maxX < 0 ? undefined : { minX, minY, maxX, maxY };
  }

  /** O(W·H): fresh copy of the image. */
  clone(): BinaryImage {
    return new BinaryImage(this.width, this.height, this.data);
  }

  /** O(W·H): true when both images have identical dimensions and pixels. */
  equals(other: BinaryImage): boolean {
    if (!(other instanceof BinaryImage)) {
      return false;
    }
    if (other.width !== this.width || other.height !== this.height) {
      return false;
    }
    for (let index = 0; index < this.data.length; index++) {
      if (this.data[index] !== other.data[index]) {
        return false;
      }
    }
    return true;
  }

  /** O(W·H): copy of the flat 0/1 pixel buffer. */
  toBits(): Uint8Array {
    return this.data.slice();
  }

  /** O(W·H): strings of `0`/`1` rows. */
  toRows(): string[] {
    const rows: string[] = [];
    for (let y = 0; y < this.height; y++) {
      let row = "";
      const offset = y * this.width;
      for (let x = 0; x < this.width; x++) {
        row += this.data[offset + x] === 1 ? "1" : "0";
      }
      rows.push(row);
    }
    return rows;
  }

  /** O(W·H): pixel-wise AND. */
  and(other: BinaryImage): BinaryImage {
    requireCompatible(this, other);
    const result = new Uint8Array(this.data.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = ((this.data[index] as number) & (other.data[index] as number)) as 0 | 1;
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(W·H): pixel-wise OR. */
  or(other: BinaryImage): BinaryImage {
    requireCompatible(this, other);
    const result = new Uint8Array(this.data.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = ((this.data[index] as number) | (other.data[index] as number)) as 0 | 1;
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** Alias for {@link or}. */
  union(other: BinaryImage): BinaryImage {
    return this.or(other);
  }

  /** Alias for {@link and}. */
  intersection(other: BinaryImage): BinaryImage {
    return this.and(other);
  }

  /** O(W·H): pixel-wise XOR. */
  xor(other: BinaryImage): BinaryImage {
    requireCompatible(this, other);
    const result = new Uint8Array(this.data.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = ((this.data[index] as number) ^ (other.data[index] as number)) as 0 | 1;
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(W·H): set difference `this AND NOT other`. */
  difference(other: BinaryImage): BinaryImage {
    requireCompatible(this, other);
    const result = new Uint8Array(this.data.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = (
        (this.data[index] as number) & (1 - (other.data[index] as number))
      ) as 0 | 1;
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(W·H): pixel-wise complement (NOT). */
  not(): BinaryImage {
    const result = new Uint8Array(this.data.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = (1 - (this.data[index] as number)) as 0 | 1;
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** Alias for {@link not}. */
  complement(): BinaryImage {
    return this.not();
  }

  /** O(W·H): shifts content by integer `(dx, dy)` pixels, clipping to the frame. */
  translate(dx: number, dy: number): BinaryImage {
    requireInteger(dx, "dx");
    requireInteger(dy, "dy");
    const result = new Uint8Array(this.data.length);
    const startY = Math.max(0, -dy);
    const endY = Math.min(this.height, this.height - dy);
    const startX = Math.max(0, -dx);
    const endX = Math.min(this.width, this.width - dx);
    for (let y = startY; y < endY; y++) {
      const sourceRow = y * this.width;
      const targetRow = (y + dy) * this.width;
      for (let x = startX; x < endX; x++) {
        result[targetRow + x + dx] = this.data[sourceRow + x] as 0 | 1;
      }
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(W·H): rotates 90 degrees clockwise (default) or counterclockwise, swapping dimensions. */
  rotate90(clockwise = true): BinaryImage {
    if (typeof clockwise !== "boolean") {
      throw new TypeError("clockwise must be a boolean");
    }
    const newWidth = this.height;
    const newHeight = this.width;
    const result = new Uint8Array(newWidth * newHeight);
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        if (this.data[y * this.width + x] !== 1) {
          continue;
        }
        const nx = clockwise ? this.height - 1 - y : y;
        const ny = clockwise ? x : this.width - 1 - x;
        result[ny * newWidth + nx] = 1;
      }
    }
    return new BinaryImage(newWidth, newHeight, result);
  }

  /** O(W·H): rotates 180 degrees. */
  rotate180(): BinaryImage {
    return this.rotate90().rotate90();
  }

  /** O(W·H): rotates 270 degrees clockwise (90 counterclockwise). */
  rotate270(): BinaryImage {
    return this.rotate90(false);
  }

  /** O(W·H): mirrors left to right. */
  flipHorizontal(): BinaryImage {
    const result = new Uint8Array(this.data.length);
    for (let y = 0; y < this.height; y++) {
      const row = y * this.width;
      for (let x = 0; x < this.width; x++) {
        result[row + (this.width - 1 - x)] = this.data[row + x] as 0 | 1;
      }
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(W·H): mirrors top to bottom. */
  flipVertical(): BinaryImage {
    const result = new Uint8Array(this.data.length);
    for (let y = 0; y < this.height; y++) {
      const target = (this.height - 1 - y) * this.width;
      const source = y * this.width;
      for (let x = 0; x < this.width; x++) {
        result[target + x] = this.data[source + x] as 0 | 1;
      }
    }
    return new BinaryImage(this.width, this.height, result);
  }

  /** O(w·h): copies an in-bounds rectangle into a new image. */
  crop(x: number, y: number, w: number, h: number): BinaryImage {
    requireInteger(x, "x");
    requireInteger(y, "y");
    requireInteger(w, "w");
    requireInteger(h, "h");
    if (w < 1 || h < 1) {
      throw new RangeError("crop width and height must be positive");
    }
    if (x < 0 || y < 0 || x + w > this.width || y + h > this.height) {
      throw new RangeError("crop rectangle must lie inside the image");
    }
    const result = new Uint8Array(w * h);
    for (let row = 0; row < h; row++) {
      const source = (y + row) * this.width + x;
      result.set(this.data.subarray(source, source + w), row * w);
    }
    return new BinaryImage(w, h, result);
  }

  /** O(W·H): builds the canonical region quadtree for this image. */
  toQuadtree(): RegionQuadtree {
    return RegionQuadtree.fromBinaryImage(this);
  }

  /** O(W·H): builds the Morton-code linear quadtree for this image. */
  toLinearQuadtree(): LinearQuadtreeImage {
    return this.toQuadtree().toLinearQuadtree();
  }

  /** O(W·H): builds the run-length representation for this image. */
  toRunLength(): RunLengthImage {
    return RunLengthImage.fromBinaryImage(this);
  }

  /** O(W·H): foreground moments; computed from the run-length representation. */
  moments(): ImageMoments {
    return this.toRunLength().moments();
  }

  /** O(W·H·α): connected-component labeling with a Part 24 union-find. */
  connectedComponents(options?: ComponentOptions): LabelImage {
    return labelBits(this.width, this.height, this.data, options);
  }

  private floodFillCore(
    first: number | PixelInput,
    second?: number | FloodFillOptions,
    third?: FloodFillOptions,
  ): FloodFillResult {
    const parsed = readFloodArguments(first, second, third);
    const result = floodFillBits(
      this.width,
      this.height,
      this.data,
      parsed.x,
      parsed.y,
      parsed.options,
    );
    return {
      image: new BinaryImage(this.width, this.height, result.bits),
      filled: result.filled,
      spans: result.spans,
      target: result.target,
      value: result.value,
    };
  }

  /** O(W·H): scanline flood fill returning a new image. */
  floodFill(x: number, y: number, options?: FloodFillOptions): BinaryImage;
  floodFill(seed: PixelInput, options?: FloodFillOptions): BinaryImage;
  floodFill(
    first: number | PixelInput,
    second?: number | FloodFillOptions,
    third?: FloodFillOptions,
  ): BinaryImage {
    return this.floodFillCore(first, second, third).image;
  }

  /** O(filled pixels + spans): scanline flood fill plus filled-pixel and span counts. */
  floodFillReport(
    x: number,
    y: number,
    options?: FloodFillOptions,
  ): FloodFillResult;
  floodFillReport(
    seed: PixelInput,
    options?: FloodFillOptions,
  ): FloodFillResult;
  floodFillReport(
    first: number | PixelInput,
    second?: number | FloodFillOptions,
    third?: FloodFillOptions,
  ): FloodFillResult {
    return this.floodFillCore(first, second, third);
  }

  /** O(W·H): exact or chamfer distance transform returned as `[y][x]` rows. */
  distanceTransform(options?: DistanceTransformOptions): number[][] {
    const flat = distanceTransformBits(
      this.width,
      this.height,
      this.data,
      options,
    );
    const rows: number[][] = new Array<number[]>(this.height);
    for (let y = 0; y < this.height; y++) {
      const row = new Array<number>(this.width);
      const offset = y * this.width;
      for (let x = 0; x < this.width; x++) {
        row[x] = flat[offset + x] as number;
      }
      rows[y] = row;
    }
    return rows;
  }

  /** O(W·H): flat row-major distance transform. */
  distanceTransformFlat(options?: DistanceTransformOptions): Float64Array {
    return distanceTransformBits(this.width, this.height, this.data, options);
  }

  /** O(W·H·w / 32): rectangular erosion over bit-packed rows. */
  erode(kernel: MorphologyKernel): BinaryImage {
    return new BinaryImage(
      this.width,
      this.height,
      morphologyBits(this.width, this.height, this.data, kernel, "erode"),
    );
  }

  /** O(W·H·w / 32): rectangular dilation over bit-packed rows. */
  dilate(kernel: MorphologyKernel): BinaryImage {
    return new BinaryImage(
      this.width,
      this.height,
      morphologyBits(this.width, this.height, this.data, kernel, "dilate"),
    );
  }

  /** O(W·H·w / 32): opening (erode then dilate). */
  opening(kernel: MorphologyKernel): BinaryImage {
    return this.erode(kernel).dilate(kernel);
  }

  /** O(W·H·w / 32): closing (dilate then erode). */
  closing(kernel: MorphologyKernel): BinaryImage {
    return this.dilate(kernel).erode(kernel);
  }

  /** O(W·H): checks the size counter, dimensions, and 0/1 pixel values. */
  validate(): true | string {
    if (this.data.length !== this.width * this.height) {
      return "pixel buffer length does not match dimensions";
    }
    if (this._size !== this.data.length) {
      return `size ${this._size} does not match pixel count ${this.data.length}`;
    }
    for (let index = 0; index < this.data.length; index++) {
      const value = this.data[index] as number;
      if (value !== 0 && value !== 1) {
        return `pixel ${index} has value ${value}`;
      }
    }
    return true;
  }

  /** O(W·H): serializes dimensions and a 0/1 bit string. */
  serialize(): string {
    let bits = "";
    for (let index = 0; index < this.data.length; index++) {
      bits += this.data[index] === 1 ? "1" : "0";
    }
    return serializeRecord("BinaryImage", {
      width: this.width,
      height: this.height,
      bits,
    });
  }
}
