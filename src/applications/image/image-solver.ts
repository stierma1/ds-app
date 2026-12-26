import {
  ContainerBase,
  parseSerialized,
  readArray,
  readObject,
  readOptionalInteger,
  readString,
  serializeRecord,
} from "../../core/index.ts";
import { BinaryImage } from "./binary-image.ts";
import { readConnectivity } from "./helpers.ts";
import { LabelImage } from "./labels.ts";
import { LinearQuadtreeImage } from "./linear-quadtree.ts";
import { RegionQuadtree } from "./region-quadtree.ts";
import { RunLengthImage } from "./run-length.ts";
import {
  splitImageIntoTiles,
  tileRaster,
} from "./tiles.ts";
import type { ImageTile, TileSpec } from "./tiles.ts";
import type {
  BinaryBitsInput,
  FloodFillResult,
} from "./binary-image.ts";
import type {
  ComponentOptions,
  DistanceTransformOptions,
  FloodFillOptions,
  ImageMoments,
  MorphologyKernel,
  PixelBounds,
  PixelInput,
  TileOptions,
  TileOrder,
} from "./types.ts";

/** Options for {@link ImageSolver}. */
export interface ImageSolverOptions {
  /** Square tile size shorthand; default 256. */
  tileSize?: number;
  /** Default tile width in pixels. */
  tileWidth?: number;
  /** Default tile height in pixels. */
  tileHeight?: number;
  /** Default tile order; `"hilbert"` unless specified. */
  tileOrder?: TileOrder;
}

/** One named image entry yielded by the solver container surface. */
export interface ImageSolverEntry {
  readonly id: string;
  readonly image: BinaryImage;
}

interface ResolvedSolverOptions {
  readonly tileWidth: number;
  readonly tileHeight: number;
  readonly order: TileOrder;
}

interface SolverRecord {
  readonly id: string;
  image: BinaryImage;
  quadtreeCache?: { version: number; value: RegionQuadtree };
  linearCache?: { version: number; value: LinearQuadtreeImage };
  runCache?: { version: number; value: RunLengthImage };
  tilesCache: Map<string, { version: number; value: TileSpec[] }>;
  tileImagesCache: Map<string, { version: number; value: ImageTile[] }>;
  componentsCache: Map<string, { version: number; value: LabelImage }>;
}

function readPositiveInteger(value: unknown, name: string): number {
  if (!Number.isInteger(value) || (value as number) < 1) {
    throw new RangeError(`${name} must be a positive integer`);
  }
  return value as number;
}

function readTileOrder(value: unknown): TileOrder {
  const order = value === undefined ? "hilbert" : value;
  if (order !== "row-major" && order !== "morton" && order !== "hilbert") {
    throw new TypeError("tileOrder must be row-major, morton, or hilbert");
  }
  return order;
}

function resolveSolverOptions(options: ImageSolverOptions | undefined): ResolvedSolverOptions {
  if (options === undefined) {
    return { tileWidth: 256, tileHeight: 256, order: "hilbert" };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("ImageSolver options must be an object");
  }
  const base = options.tileSize === undefined
    ? 256
    : readPositiveInteger(options.tileSize, "tileSize");
  const tileWidth = options.tileWidth === undefined
    ? base
    : readPositiveInteger(options.tileWidth, "tileWidth");
  const tileHeight = options.tileHeight === undefined
    ? options.tileWidth === undefined
      ? base
      : tileWidth
    : readPositiveInteger(options.tileHeight, "tileHeight");
  return {
    tileWidth,
    tileHeight,
    order: readTileOrder(options.tileOrder),
  };
}

function assertId(value: unknown, name = "id"): asserts value is string {
  if (typeof value !== "string" || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

/**
 * Stateful A11 image solver. It owns named {@link BinaryImage} layers and lazily caches derived
 * representations (region quadtree, linear quadtree, run-length encoding, ordered tiles, and
 * component labels) keyed by each image's mutation version. Boolean operations combine the cached
 * region quadtrees in lockstep; moments and labels can use the run-length and union-find paths.
 */
export class ImageSolver extends ContainerBase<ImageSolverEntry> {
  private readonly defaults: ResolvedSolverOptions;
  private readonly records = new Map<string, SolverRecord>();

  /** O(1): stores options and creates an empty solver. */
  constructor(options?: ImageSolverOptions) {
    super();
    this.defaults = resolveSolverOptions(options);
  }

  /** O(1): solver default tile order. */
  get tileOrder(): TileOrder {
    return this.defaults.order;
  }

  /** O(1): solver default tile width. */
  get tileWidth(): number {
    return this.defaults.tileWidth;
  }

  /** O(1): solver default tile height. */
  get tileHeight(): number {
    return this.defaults.tileHeight;
  }

  private resetCaches(record: SolverRecord): void {
    record.quadtreeCache = undefined;
    record.linearCache = undefined;
    record.runCache = undefined;
    record.tilesCache.clear();
    record.tileImagesCache.clear();
    record.componentsCache.clear();
  }

  /** O(1): inserts a new named image; duplicate ids throw RangeError. */
  add(id: string, image: BinaryImage): BinaryImage {
    assertId(id);
    if (!(image instanceof BinaryImage)) {
      throw new TypeError("image must be a BinaryImage");
    }
    if (this.records.has(id)) {
      throw new RangeError(`image ${id} already exists`);
    }
    this.records.set(id, {
      id,
      image,
      tilesCache: new Map(),
      tileImagesCache: new Map(),
      componentsCache: new Map(),
    });
    this._size = this.records.size;
    this.touch();
    return image;
  }

  /** Alias for {@link add}. */
  insert(id: string, image: BinaryImage): BinaryImage {
    return this.add(id, image);
  }

  /** O(W·H): creates and inserts an image from flat bits, a BitSet, rows, or a bit string. */
  addBits(
    id: string,
    bits: BinaryBitsInput,
    width: number,
    height: number,
  ): BinaryImage {
    return this.add(id, new BinaryImage(width, height, bits));
  }

  /** O(1): inserts or replaces a named image and drops its cached derivations. */
  set(id: string, image: BinaryImage): BinaryImage {
    assertId(id);
    if (!(image instanceof BinaryImage)) {
      throw new TypeError("image must be a BinaryImage");
    }
    const existing = this.records.get(id);
    if (existing === undefined) {
      return this.add(id, image);
    }
    existing.image = image;
    this.resetCaches(existing);
    this.touch();
    return image;
  }

  /** O(1): named image, or undefined when absent. */
  get(id: string): BinaryImage | undefined {
    assertId(id);
    return this.records.get(id)?.image;
  }

  /** O(1): membership test. */
  has(id: string): boolean {
    assertId(id);
    return this.records.has(id);
  }

  /** O(1): removes a named image and its caches. */
  delete(id: string): boolean {
    assertId(id);
    if (!this.records.delete(id)) {
      return false;
    }
    this._size = this.records.size;
    this.touch();
    return true;
  }

  /** Alias for {@link delete}. */
  remove(id: string): boolean {
    return this.delete(id);
  }

  /** O(n): ids in insertion order. */
  ids(): string[] {
    return [...this.records.keys()];
  }

  /** O(n): snapshot of named entries in insertion order. */
  toArray(): ImageSolverEntry[] {
    return [...this.records.values()].map((record) => ({
      id: record.id,
      image: record.image,
    }));
  }

  /** O(n) snapshot iterator; throws ConcurrentModificationError after mutation. */
  [Symbol.iterator](): IterableIterator<ImageSolverEntry> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): removes every named image and cache. */
  clear(): void {
    this.records.clear();
    this._size = 0;
    this.touch();
  }

  private require(id: string): SolverRecord {
    assertId(id);
    const record = this.records.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown image ${id}`);
    }
    return record;
  }

  /** O(1) cached, O(W·H) build: canonical region quadtree for a named image. */
  quadtree(id: string): RegionQuadtree {
    const record = this.require(id);
    const version = record.image.version;
    if (record.quadtreeCache?.version !== version) {
      record.quadtreeCache = {
        version,
        value: RegionQuadtree.fromBinaryImage(record.image),
      };
    }
    return record.quadtreeCache.value;
  }

  /** O(1) cached, O(W·H) build: linear Morton quadtree for a named image. */
  linearQuadtree(id: string): LinearQuadtreeImage {
    const record = this.require(id);
    const version = record.image.version;
    if (record.linearCache?.version !== version) {
      record.linearCache = {
        version,
        value: LinearQuadtreeImage.fromRegionQuadtree(this.quadtree(id)),
      };
    }
    return record.linearCache.value;
  }

  /** O(1) cached, O(W·H) build: run-length encoding for a named image. */
  runLength(id: string): RunLengthImage {
    const record = this.require(id);
    const version = record.image.version;
    if (record.runCache?.version !== version) {
      record.runCache = {
        version,
        value: RunLengthImage.fromBinaryImage(record.image),
      };
    }
    return record.runCache.value;
  }

  private effectiveTiles(options?: TileOptions): {
    tileWidth: number;
    tileHeight: number;
    order: TileOrder;
  } {
    if (options !== undefined) {
      if (options === null || typeof options !== "object" || Array.isArray(options)) {
        throw new TypeError("tile options must be an object");
      }
    }
    const order = options?.order === undefined
      ? this.defaults.order
      : readTileOrder(options.order);
    let tileWidth: number;
    if (options?.tileWidth !== undefined) {
      tileWidth = readPositiveInteger(options.tileWidth, "tileWidth");
    } else if (options?.tileSize !== undefined) {
      tileWidth = readPositiveInteger(options.tileSize, "tileSize");
    } else {
      tileWidth = this.defaults.tileWidth;
    }
    let tileHeight: number;
    if (options?.tileHeight !== undefined) {
      tileHeight = readPositiveInteger(options.tileHeight, "tileHeight");
    } else if (options?.tileSize !== undefined) {
      tileHeight = readPositiveInteger(options.tileSize, "tileSize");
    } else {
      tileHeight = this.defaults.tileHeight;
    }
    return { tileWidth, tileHeight, order };
  }

  /** O(1) cached, O(tiles log tiles): ordered tile metadata for a named image. */
  tiles(id: string, options?: TileOptions): TileSpec[] {
    const record = this.require(id);
    const effective = this.effectiveTiles(options);
    const key = `${effective.order}:${effective.tileWidth}:${effective.tileHeight}`;
    const version = record.image.version;
    const cached = record.tilesCache.get(key);
    if (cached?.version !== version) {
      const value = tileRaster(record.image.width, record.image.height, {
        order: effective.order,
        tileWidth: effective.tileWidth,
        tileHeight: effective.tileHeight,
      });
      record.tilesCache.set(key, { version, value });
      return value;
    }
    return cached.value;
  }

  /** O(1) cached, O(W·H) build: ordered tiles with sliced tile images. */
  tileImages(id: string, options?: TileOptions): ImageTile[] {
    const record = this.require(id);
    const effective = this.effectiveTiles(options);
    const key = `${effective.order}:${effective.tileWidth}:${effective.tileHeight}`;
    const version = record.image.version;
    const cached = record.tileImagesCache.get(key);
    if (cached?.version !== version) {
      const value = splitImageIntoTiles(record.image, {
        order: effective.order,
        tileWidth: effective.tileWidth,
        tileHeight: effective.tileHeight,
      });
      record.tileImagesCache.set(key, { version, value });
      return value;
    }
    return cached.value;
  }

  /** O(1) cached, O(W·H·α) build: connected components of a named image. */
  connectedComponents(id: string, options?: ComponentOptions): LabelImage {
    const record = this.require(id);
    const connectivity = readConnectivity(options?.connectivity, 4);
    const key = String(connectivity);
    const version = record.image.version;
    const cached = record.componentsCache.get(key);
    if (cached?.version !== version) {
      const value = record.image.connectedComponents({ connectivity });
      record.componentsCache.set(key, { version, value });
      return value;
    }
    return cached.value;
  }

  /** O(W·H): distance transform of a named image. */
  distanceTransform(id: string, options?: DistanceTransformOptions): number[][] {
    return this.require(id).image.distanceTransform(options);
  }

  /** O(W·H): flat distance transform of a named image. */
  distanceTransformFlat(
    id: string,
    options?: DistanceTransformOptions,
  ): Float64Array {
    return this.require(id).image.distanceTransformFlat(options);
  }

  /** O(filled pixels): scanline flood fill of a named image returning a new image. */
  floodFill(
    id: string,
    x: number,
    y: number,
    options?: FloodFillOptions,
  ): BinaryImage;
  floodFill(
    id: string,
    seed: PixelInput,
    options?: FloodFillOptions,
  ): BinaryImage;
  floodFill(
    id: string,
    first: number | PixelInput,
    second?: number | FloodFillOptions,
    third?: FloodFillOptions,
  ): BinaryImage {
    const image = this.require(id).image;
    if (typeof first === "number") {
      if (typeof second !== "number") {
        throw new TypeError("y must be a number when x is passed first");
      }
      return image.floodFill(first, second, third);
    }
    return image.floodFill(first, second as FloodFillOptions | undefined);
  }

  /** O(filled pixels): flood fill report including frontier statistics. */
  floodFillReport(
    id: string,
    x: number,
    y: number,
    options?: FloodFillOptions,
  ): FloodFillResult;
  floodFillReport(
    id: string,
    seed: PixelInput,
    options?: FloodFillOptions,
  ): FloodFillResult;
  floodFillReport(
    id: string,
    first: number | PixelInput,
    second?: number | FloodFillOptions,
    third?: FloodFillOptions,
  ): FloodFillResult {
    const image = this.require(id).image;
    if (typeof first === "number") {
      if (typeof second !== "number") {
        throw new TypeError("y must be a number when x is passed first");
      }
      return image.floodFillReport(first, second, third);
    }
    return image.floodFillReport(first, second as FloodFillOptions | undefined);
  }

  /** O(W·H·w / 32): erosion of a named image. */
  erode(id: string, kernel: MorphologyKernel): BinaryImage {
    return this.require(id).image.erode(kernel);
  }

  /** O(W·H·w / 32): dilation of a named image. */
  dilate(id: string, kernel: MorphologyKernel): BinaryImage {
    return this.require(id).image.dilate(kernel);
  }

  /** O(W·H·w / 32): opening (erode then dilate). */
  opening(id: string, kernel: MorphologyKernel): BinaryImage {
    return this.require(id).image.opening(kernel);
  }

  /** O(W·H·w / 32): closing (dilate then erode). */
  closing(id: string, kernel: MorphologyKernel): BinaryImage {
    return this.require(id).image.closing(kernel);
  }

  /** O(nodes of both trees) cached: union of two named images through their quadtrees. */
  union(a: string, b: string): BinaryImage {
    return this.quadtree(a).union(this.quadtree(b)).toBinaryImage();
  }

  /** O(nodes of both trees) cached: intersection through region quadtrees. */
  intersection(a: string, b: string): BinaryImage {
    return this.quadtree(a).intersection(this.quadtree(b)).toBinaryImage();
  }

  /** O(nodes of both trees) cached: symmetric difference through region quadtrees. */
  xor(a: string, b: string): BinaryImage {
    return this.quadtree(a).xor(this.quadtree(b)).toBinaryImage();
  }

  /** O(nodes of both trees) cached: difference `a AND NOT b` through region quadtrees. */
  difference(a: string, b: string): BinaryImage {
    return this.quadtree(a).difference(this.quadtree(b)).toBinaryImage();
  }

  /** O(nodes) cached: complement of a named image inside its frame. */
  complement(id: string): BinaryImage {
    return this.quadtree(id).not().toBinaryImage();
  }

  /** O(W·H): translated copy of a named image. */
  translate(id: string, dx: number, dy: number): BinaryImage {
    return this.require(id).image.translate(dx, dy);
  }

  /** O(W·H): rotated copy of a named image. */
  rotate90(id: string, clockwise = true): BinaryImage {
    return this.require(id).image.rotate90(clockwise);
  }

  /** O(W·H): 180-degree rotated copy of a named image. */
  rotate180(id: string): BinaryImage {
    return this.require(id).image.rotate180();
  }

  /** O(W·H): 270-degree rotated copy of a named image. */
  rotate270(id: string): BinaryImage {
    return this.require(id).image.rotate270();
  }

  /** O(W·H): horizontally mirrored copy of a named image. */
  flipHorizontal(id: string): BinaryImage {
    return this.require(id).image.flipHorizontal();
  }

  /** O(W·H): vertically mirrored copy of a named image. */
  flipVertical(id: string): BinaryImage {
    return this.require(id).image.flipVertical();
  }

  /** O(w·h): cropped copy of a named image. */
  crop(id: string, x: number, y: number, w: number, h: number): BinaryImage {
    return this.require(id).image.crop(x, y, w, h);
  }

  /** O(runs) cached: foreground moments of a named image. */
  moments(id: string): ImageMoments {
    return this.runLength(id).moments();
  }

  /** O(W·H): bounding box of foreground pixels in a named image. */
  boundingBox(id: string): PixelBounds | undefined {
    return this.require(id).image.boundingBox();
  }

  /** O(images + cached derivations): validates images and every fresh cache. */
  validate(): true | string {
    if (this._size !== this.records.size) {
      return `size ${this._size} does not match record count ${this.records.size}`;
    }
    for (const record of this.records.values()) {
      if (typeof record.id !== "string" || record.id.length === 0) {
        return "record id is invalid";
      }
      if (!(record.image instanceof BinaryImage)) {
        return `image ${record.id} is not a BinaryImage`;
      }
      const validation = record.image.validate();
      if (validation !== true) {
        return `image ${record.id}: ${validation}`;
      }
      const version = record.image.version;
      if (record.quadtreeCache?.version === version) {
        const result = record.quadtreeCache.value.validate();
        if (result !== true) {
          return `image ${record.id} quadtree cache: ${result}`;
        }
      }
      if (record.linearCache?.version === version) {
        const result = record.linearCache.value.validate();
        if (result !== true) {
          return `image ${record.id} linear cache: ${result}`;
        }
      }
      if (record.runCache?.version === version) {
        const result = record.runCache.value.validate();
        if (result !== true) {
          return `image ${record.id} run cache: ${result}`;
        }
      }
      for (const [key, entry] of record.tilesCache) {
        if (entry.version !== version) {
          continue;
        }
        for (let index = 0; index < entry.value.length; index++) {
          const tile = entry.value[index] as TileSpec;
          if (
            tile.index !== index ||
            tile.x < 0 ||
            tile.y < 0 ||
            tile.x + tile.width > record.image.width ||
            tile.y + tile.height > record.image.height
          ) {
            return `image ${record.id} tile cache ${key} has an invalid tile`;
          }
        }
      }
      for (const [key, entry] of record.tileImagesCache) {
        if (entry.version !== version) {
          continue;
        }
        for (const tile of entry.value) {
          if (
            tile.width !== tile.image.width ||
            tile.height !== tile.image.height
          ) {
            return `image ${record.id} tile image cache ${key} has mismatched slices`;
          }
          const result = tile.image.validate();
          if (result !== true) {
            return `image ${record.id} tile image cache ${key}: ${result}`;
          }
        }
      }
      for (const [key, entry] of record.componentsCache) {
        if (entry.version !== version) {
          continue;
        }
        const result = entry.value.validate();
        if (result !== true) {
          return `image ${record.id} component cache ${key}: ${result}`;
        }
      }
    }
    return true;
  }

  /** O(W·H per image): serializes solver options and named images. */
  serialize(): string {
    return serializeRecord("ImageSolver", {
      options: {
        tileWidth: this.defaults.tileWidth,
        tileHeight: this.defaults.tileHeight,
        tileOrder: this.defaults.order,
      },
      images: [...this.records.values()].map((record) => ({
        id: record.id,
        image: JSON.parse(record.image.serialize()),
      })),
    });
  }

  /** O(W·H per image): restores a solver; whose derived caches rebuild lazily. */
  static deserialize(json: unknown): ImageSolver {
    const record = parseSerialized(json, "ImageSolver");
    const rawOptions = record.options === undefined
      ? undefined
      : readObject(record.options, "options");
    const options: ImageSolverOptions = {};
    if (rawOptions !== undefined) {
      const tileWidth = readOptionalInteger(rawOptions, "tileWidth");
      const tileHeight = readOptionalInteger(rawOptions, "tileHeight");
      if (tileWidth !== undefined) options.tileWidth = tileWidth;
      if (tileHeight !== undefined) options.tileHeight = tileHeight;
      if (rawOptions.tileOrder !== undefined) {
        options.tileOrder = readTileOrder(rawOptions.tileOrder);
      }
    }
    const solver = new ImageSolver(options);
    const rawImages = readArray(record, "images");
    for (let index = 0; index < rawImages.length; index++) {
      const rawImage = readObject(rawImages[index], `images[${index}]`);
      const id = readString(rawImage, "id");
      const image = BinaryImage.deserialize(rawImage.image);
      solver.add(id, image);
    }
    return solver;
  }
}
