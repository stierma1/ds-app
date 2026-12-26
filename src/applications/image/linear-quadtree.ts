import {
  parseSerialized,
  readArray,
  readInteger,
  serializeRecord,
} from "../../core/index.ts";
import { mortonCellBounds, mortonCode } from "../../quadtrees/index.ts";
import type { Bounds } from "../../core/index.ts";
import { BinaryImage } from "./binary-image.ts";
import {
  exactLog2,
  nextPowerOfTwo,
  readBit,
  requireDimensions,
} from "./helpers.ts";
import { RegionQuadtree } from "./region-quadtree.ts";
import type { Bit, MortonLeaf, QuadtreeBlock } from "./types.ts";

function compareBigInt(a: bigint, b: bigint): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/**
 * Linear quadtree image: only the foreground (value 1) maximal blocks of a region quadtree are
 * stored, each as a Morton code plus depth. Background is implicit, so sparse rasters cost
 * O(black leaves) space and can be written out in ascending Morton order for disk storage or
 * Hilbert-ordered tiling.
 */
export class LinearQuadtreeImage {
  readonly width: number;
  readonly height: number;
  readonly paddedSize: number;
  readonly levels: number;
  readonly bounds: Bounds;
  private readonly records: MortonLeaf[];

  /** O(k log k): validates aligned blocks and stores them in ascending Morton order. */
  constructor(width: number, height: number, blocks?: Iterable<QuadtreeBlock>) {
    requireDimensions(width, height);
    this.width = width;
    this.height = height;
    this.paddedSize = nextPowerOfTwo(Math.max(width, height));
    this.levels = exactLog2(this.paddedSize);
    this.bounds = { min: [0, 0], max: [this.paddedSize, this.paddedSize] };
    const records: MortonLeaf[] = [];
    if (blocks !== undefined) {
      if (
        blocks === null ||
        typeof blocks !== "object" ||
        typeof (blocks as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
          "function"
      ) {
        throw new TypeError("blocks must be an iterable of quadtree blocks");
      }
      for (const block of blocks) {
        if (block === null || typeof block !== "object" || Array.isArray(block)) {
          throw new TypeError("quadtree block must be an object");
        }
        const value = block.value === undefined ? 1 : readBit(block.value, "block value");
        if (value === 0) {
          continue;
        }
        const { x, y, size } = block;
        if (
          !Number.isInteger(x) ||
          !Number.isInteger(y) ||
          !Number.isInteger(size) ||
          size < 1
        ) {
          throw new RangeError("block x, y, and size must be integers with size >= 1");
        }
        if ((size & (size - 1)) !== 0) {
          throw new RangeError("block size must be a power of two");
        }
        if (x % size !== 0 || y % size !== 0) {
          throw new RangeError("block must be aligned to its size");
        }
        if (x < 0 || y < 0 || x + size > width || y + size > height) {
          throw new RangeError("foreground block must lie inside the image frame");
        }
        const level = this.levels - exactLog2(size);
        if (level < 0) {
          throw new RangeError("block is larger than the padded quadtree square");
        }
        records.push({
          x,
          y,
          size,
          level,
          code: mortonCode([x, y], this.bounds, this.levels),
          prefix: level === 0 ? 0n : mortonCode([x, y], this.bounds, level),
        });
      }
    }
    records.sort((a, b) => compareBigInt(a.code, b.code));
    for (let index = 1; index < records.length; index++) {
      const previous = records[index - 1] as MortonLeaf;
      const current = records[index] as MortonLeaf;
      const previousEnd =
        previous.code + BigInt(previous.size) * BigInt(previous.size);
      if (current.code < previousEnd) {
        throw new RangeError("foreground blocks must not overlap");
      }
    }
    this.records = records;
  }

  /** O(leaves): extracts only the black leaves of a region quadtree. */
  static fromRegionQuadtree(tree: RegionQuadtree): LinearQuadtreeImage {
    if (!(tree instanceof RegionQuadtree)) {
      throw new TypeError("tree must be a RegionQuadtree");
    }
    const blocks: QuadtreeBlock[] = [];
    for (const leaf of tree.leaves()) {
      if (leaf.value === 1) {
        blocks.push({ x: leaf.x, y: leaf.y, size: leaf.size, value: 1 });
      }
    }
    return new LinearQuadtreeImage(tree.width, tree.height, blocks);
  }

  /** O(W·H): builds the linear form from a dense image. */
  static fromBinaryImage(image: BinaryImage): LinearQuadtreeImage {
    return LinearQuadtreeImage.fromRegionQuadtree(
      RegionQuadtree.fromBinaryImage(image),
    );
  }

  /** O(leaves): restores a validated linear quadtree from serialized `(prefix, level)` pairs. */
  static deserialize(json: unknown): LinearQuadtreeImage {
    const record = parseSerialized(json, "LinearQuadtreeImage");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    requireDimensions(width, height);
    const paddedSize = nextPowerOfTwo(Math.max(width, height));
    const bounds: Bounds = { min: [0, 0], max: [paddedSize, paddedSize] };
    const rawLeaves = readArray(record, "leaves");
    const blocks: QuadtreeBlock[] = [];
    for (let index = 0; index < rawLeaves.length; index++) {
      const raw = rawLeaves[index];
      if (!Array.isArray(raw) || raw.length !== 2) {
        throw new TypeError(`leaves[${index}] must be [prefix, level]`);
      }
      const rawPrefix = raw[0];
      const level = raw[1];
      if (typeof rawPrefix !== "string" || !/^(0|[1-9][0-9]*)$/.test(rawPrefix)) {
        throw new TypeError(`leaves[${index}][0] must be a decimal Morton prefix`);
      }
      if (typeof level !== "number" || !Number.isInteger(level) || level < 0) {
        throw new TypeError(`leaves[${index}][1] must be a non-negative integer`);
      }
      if (level > exactLog2(paddedSize)) {
        throw new RangeError(`leaves[${index}] level exceeds the quadtree depth`);
      }
      const prefix = BigInt(rawPrefix);
      const cell = mortonCellBounds(prefix, bounds, level);
      const x = Math.round(cell.min[0] as number);
      const y = Math.round(cell.min[1] as number);
      const size = paddedSize >> level;
      blocks.push({ x, y, size, value: 1 });
    }
    const result = new LinearQuadtreeImage(width, height, blocks);
    const validation = result.validate();
    if (validation !== true) {
      throw new TypeError(`Invalid LinearQuadtreeImage payload: ${validation}`);
    }
    return result;
  }

  /** O(1): number of stored black leaves. */
  get leafCount(): number {
    return this.records.length;
  }

  /** O(k): copy of stored leaves in ascending Morton-code order. */
  leaves(): MortonLeaf[] {
    return this.records.map((leaf) => ({ ...leaf }));
  }

  /** O(k): ascending full-resolution Morton codes of stored leaves. */
  codes(): bigint[] {
    return this.records.map((leaf) => leaf.code);
  }

  /** O(log k): 0/1 pixel value, or undefined outside the image frame. */
  get(x: number, y: number): Bit | undefined {
    if (!Number.isInteger(x)) {
      throw new TypeError("x must be an integer");
    }
    if (!Number.isInteger(y)) {
      throw new TypeError("y must be an integer");
    }
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      return undefined;
    }
    const target = mortonCode([x, y], this.bounds, this.levels);
    let low = 0;
    let high = this.records.length - 1;
    let found = -1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const code = (this.records[middle] as MortonLeaf).code;
      if (code <= target) {
        found = middle;
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
    if (found < 0) {
      return 0;
    }
    const leaf = this.records[found] as MortonLeaf;
    const end = leaf.code + BigInt(leaf.size) * BigInt(leaf.size);
    return target < end ? 1 : 0;
  }

  /** O(leaves · levels): rebuilds the canonical region quadtree. */
  toRegionQuadtree(): RegionQuadtree {
    const blocks: QuadtreeBlock[] = this.records.map((leaf) => ({
      x: leaf.x,
      y: leaf.y,
      size: leaf.size,
      value: 1 as const,
    }));
    return RegionQuadtree.fromBlocks(this.width, this.height, blocks);
  }

  /** O(black area): materializes a dense binary image. */
  toBinaryImage(): BinaryImage {
    const bits = new Uint8Array(this.width * this.height);
    for (const leaf of this.records) {
      for (let y = leaf.y; y < leaf.y + leaf.size; y++) {
        const offset = y * this.width;
        bits.fill(1, offset + leaf.x, offset + leaf.x + leaf.size);
      }
    }
    return new BinaryImage(this.width, this.height, bits);
  }

  /** O(k): true when both linear quadtrees store the same leaves. */
  equals(other: LinearQuadtreeImage): boolean {
    if (
      !(other instanceof LinearQuadtreeImage) ||
      other.width !== this.width ||
      other.height !== this.height ||
      other.records.length !== this.records.length
    ) {
      return false;
    }
    for (let index = 0; index < this.records.length; index++) {
      const a = this.records[index] as MortonLeaf;
      const b = other.records[index] as MortonLeaf;
      if (
        a.x !== b.x ||
        a.y !== b.y ||
        a.size !== b.size ||
        a.level !== b.level ||
        a.code !== b.code ||
        a.prefix !== b.prefix
      ) {
        return false;
      }
    }
    return true;
  }

  /** O(k): checks sorted disjoint leaves, alignment, Morton addresses, and frame containment. */
  validate(): true | string {
    let previousEnd = -1n;
    for (let index = 0; index < this.records.length; index++) {
      const leaf = this.records[index] as MortonLeaf;
      if (
        !Number.isInteger(leaf.x) ||
        !Number.isInteger(leaf.y) ||
        !Number.isInteger(leaf.size) ||
        leaf.size < 1 ||
        (leaf.size & (leaf.size - 1)) !== 0
      ) {
        return "leaf has invalid geometry";
      }
      if (leaf.x % leaf.size !== 0 || leaf.y % leaf.size !== 0) {
        return "leaf is not aligned to its size";
      }
      if (
        leaf.x < 0 ||
        leaf.y < 0 ||
        leaf.x + leaf.size > this.width ||
        leaf.y + leaf.size > this.height
      ) {
        return "black leaf lies outside the image frame";
      }
      const expectedLevel = this.levels - exactLog2(leaf.size);
      if (leaf.level !== expectedLevel) {
        return "leaf level does not match its size";
      }
      const expectedCode = mortonCode(
        [leaf.x, leaf.y],
        this.bounds,
        this.levels,
      );
      if (leaf.code !== expectedCode) {
        return "leaf Morton code does not match its coordinates";
      }
      const expectedPrefix = leaf.level === 0
        ? 0n
        : mortonCode([leaf.x, leaf.y], this.bounds, leaf.level);
      if (leaf.prefix !== expectedPrefix) {
        return "leaf Morton prefix does not match its coordinates";
      }
      const decoded = mortonCellBounds(
        leaf.prefix,
        this.bounds,
        leaf.level,
      );
      if (
        Math.round(decoded.min[0] as number) !== leaf.x ||
        Math.round(decoded.min[1] as number) !== leaf.y
      ) {
        return "leaf Morton prefix decodes to different coordinates";
      }
      if (BigInt(leaf.code) <= previousEnd) {
        return "leaves are not sorted disjoint Morton intervals";
      }
      previousEnd = leaf.code + BigInt(leaf.size) * BigInt(leaf.size) - 1n;
    }
    return true;
  }

  /** O(k): serializes dimensions and `(prefix, level)` pairs. */
  serialize(): string {
    return serializeRecord("LinearQuadtreeImage", {
      width: this.width,
      height: this.height,
      leaves: this.records.map((leaf) => [leaf.prefix.toString(), leaf.level]),
    });
  }
}
