import { mortonCode } from "../../quadtrees/index.ts";
import { BinaryImage } from "./binary-image.ts";
import { requireDimensions, requireInteger } from "./helpers.ts";
import type { TileOptions, TileOrder } from "./types.ts";

/** Metadata for one tile in storage order. */
export interface TileSpec {
  /** Position after applying the requested order. */
  readonly index: number;
  readonly order: TileOrder;
  readonly col: number;
  readonly row: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  /** Morton code of the tile's `(col, row)` cell in the padded tile grid. */
  readonly morton: bigint;
  /** Hilbert distance of the tile's `(col, row)` cell in the padded tile grid. */
  readonly hilbert: bigint;
  /** Key for the selected `order` (row-major ordinal, Morton code, or Hilbert distance). */
  readonly key: bigint;
}

/** A tile specification together with its sliced binary image. */
export interface ImageTile extends TileSpec {
  readonly image: BinaryImage;
}

function ceilLog2(value: number): number {
  let bits = 0;
  let scale = 1;
  while (scale < value) {
    scale *= 2;
    bits++;
  }
  return bits;
}

function hilbertIndexForTile(x: number, y: number, bits: number): bigint {
  const scale = 2 ** bits;
  let px = x;
  let py = y;
  let distance = 0n;
  for (let step = scale / 2; step >= 1; step /= 2) {
    const rx = Math.floor(px / step) % 2;
    const ry = Math.floor(py / step) % 2;
    distance += BigInt(step) * BigInt(step) * BigInt((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        px = scale - 1 - px;
        py = scale - 1 - py;
      }
      const swap = px;
      px = py;
      py = swap;
    }
  }
  return distance;
}

function readTileOrder(value: unknown): TileOrder {
  const order = value === undefined ? "hilbert" : value;
  if (order !== "row-major" && order !== "morton" && order !== "hilbert") {
    throw new TypeError("tile order must be row-major, morton, or hilbert");
  }
  return order;
}

function readPositiveInteger(value: unknown, name: string): number {
  if (!Number.isInteger(value) || (value as number) < 1) {
    throw new RangeError(`${name} must be a positive integer`);
  }
  return value as number;
}

function resolveTiles(width: number, height: number, options?: TileOptions): TileSpec[] {
  requireDimensions(width, height);
  if (options !== undefined) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("tile options must be an object");
    }
  }
  const order = readTileOrder(options?.order);
  let tileWidth: number;
  if (options?.tileWidth !== undefined) {
    tileWidth = readPositiveInteger(options.tileWidth, "tileWidth");
  } else if (options?.tileSize !== undefined) {
    tileWidth = readPositiveInteger(options.tileSize, "tileSize");
  } else {
    tileWidth = 256;
  }
  const tileHeight = options?.tileHeight === undefined
    ? tileWidth
    : readPositiveInteger(options.tileHeight, "tileHeight");
  const columns = Math.ceil(width / tileWidth);
  const rows = Math.ceil(height / tileHeight);
  const bits = Math.max(1, ceilLog2(Math.max(columns, rows)));
  const scale = 2 ** bits;
  const bounds = { min: [0, 0], max: [scale, scale] };
  type SortableSpec = TileSpec & { readonly rowMajor: bigint };
  const specs: SortableSpec[] = [];
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < columns; col++) {
      const x = col * tileWidth;
      const y = row * tileHeight;
      const rowMajor = BigInt(row * columns + col);
      const morton = mortonCode([col, row], bounds, bits);
      const hilbert = hilbertIndexForTile(col, row, bits);
      const key = order === "row-major"
        ? rowMajor
        : order === "morton"
        ? morton
        : hilbert;
      specs.push({
        index: 0,
        order,
        col,
        row,
        x,
        y,
        width: Math.min(tileWidth, width - x),
        height: Math.min(tileHeight, height - y),
        morton,
        hilbert,
        key,
        rowMajor,
      });
    }
  }
  specs.sort((a, b) => {
    if (a.key < b.key) return -1;
    if (a.key > b.key) return 1;
    return a.rowMajor < b.rowMajor ? -1 : a.rowMajor > b.rowMajor ? 1 : 0;
  });
  return specs.map((spec, index) => {
    const { rowMajor: _rowMajor, ...rest } = spec;
    return { ...rest, index };
  });
}

/**
 * Orders tiles of a `width × height` raster by row-major, Morton, or Hilbert key. Tile coordinates
 * are quantized in the smallest power-of-two tile grid; the final partial tiles are clipped to the
 * image frame.
 */
export function tileRaster(
  width: number,
  height: number,
  options?: TileOptions,
): TileSpec[] {
  return resolveTiles(width, height, options);
}

/** O(W·H): splits a binary image into ordered tiles and slices each tile image. */
export function splitImageIntoTiles(
  image: BinaryImage,
  options?: TileOptions,
): ImageTile[] {
  if (!(image instanceof BinaryImage)) {
    throw new TypeError("image must be a BinaryImage");
  }
  return resolveTiles(image.width, image.height, options).map((spec) => ({
    ...spec,
    image: image.crop(spec.x, spec.y, spec.width, spec.height),
  }));
}

/** O(W·H): places image tiles back into a dense binary image. */
export function reassembleImageTiles(
  tiles: Iterable<ImageTile>,
  width: number,
  height: number,
): BinaryImage {
  requireDimensions(width, height);
  const bits = new Uint8Array(width * height);
  let covered = 0;
  for (const tile of tiles) {
    if (tile === null || typeof tile !== "object") {
      throw new TypeError("tile must be an object");
    }
    if (!(tile.image instanceof BinaryImage)) {
      throw new TypeError("tile.image must be a BinaryImage");
    }
    requireInteger(tile.x, "tile.x");
    requireInteger(tile.y, "tile.y");
    requireInteger(tile.width, "tile.width");
    requireInteger(tile.height, "tile.height");
    if (
      tile.width !== tile.image.width ||
      tile.height !== tile.image.height
    ) {
      throw new RangeError("tile dimensions must match its image");
    }
    if (
      tile.x < 0 ||
      tile.y < 0 ||
      tile.x + tile.width > width ||
      tile.y + tile.height > height
    ) {
      throw new RangeError("tile lies outside the destination image");
    }
    const tileBits = tile.image.toBits();
    for (let row = 0; row < tile.height; row++) {
      const source = row * tile.width;
      const target = (tile.y + row) * width + tile.x;
      bits.set(tileBits.subarray(source, source + tile.width), target);
    }
    covered += tile.width * tile.height;
  }
  if (covered !== width * height) {
    throw new RangeError("tiles must cover the image area");
  }
  return new BinaryImage(width, height, bits);
}
